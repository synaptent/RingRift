import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';
import { ScenarioPickerModal } from '../../../src/client/components/ScenarioPickerModal';
import type { ScenarioPickerModalProps } from '../../../src/client/components/ScenarioPickerModal';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../../src/client/sandbox/scenarioTypes';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import * as scenarioLoader from '../../../src/client/sandbox/scenarioLoader';
import * as statePersistence from '../../../src/client/sandbox/statePersistence';

// Mock scenarioLoader module
jest.mock('../../../src/client/sandbox/scenarioLoader', () => ({
  loadVectorScenarios: jest.fn(),
  loadCuratedScenarios: jest.fn(),
  loadCustomScenarios: jest.fn(),
  deleteCustomScenario: jest.fn(),
  filterScenarios: jest.fn((scenarios) => scenarios),
}));

// Mock statePersistence module
jest.mock('../../../src/client/sandbox/statePersistence', () => ({
  readScenarioPreview: jest.fn(),
  exportDamagedScenarioList: jest.fn(),
  exportScenarioToFile: jest.fn(),
}));

const mockLoadVectorScenarios = scenarioLoader.loadVectorScenarios as jest.Mock;
const mockLoadCuratedScenarios = scenarioLoader.loadCuratedScenarios as jest.Mock;
const mockLoadCustomScenarios = scenarioLoader.loadCustomScenarios as jest.Mock;
const mockDeleteCustomScenario = scenarioLoader.deleteCustomScenario as jest.Mock;
const mockFilterScenarios = scenarioLoader.filterScenarios as jest.Mock;
const mockExportScenarioToFile = statePersistence.exportScenarioToFile as jest.Mock;

const createMockScenario = (
  id: string,
  name: string,
  category: string = 'basics'
): LoadableScenario => ({
  id,
  name,
  description: `Description for ${name}`,
  category: category as any,
  boardType: 'square8',
  playerCount: 2,
  tags: [],
  difficulty: 'beginner',
  // Minimal metadata required by ScenarioMetadata/LoadableScenario
  createdAt: '2025-01-01T00:00:00.000Z',
  source: 'custom',
  state: serializeGameState(createTestGameState({ currentPlayer: 1 })),
});

const mockReadPreview = jest.mocked(statePersistence.readScenarioPreview);
const preview = (scenario: LoadableScenario) => ({ scenario, sourceId: scenario.id });

let consoleErrorSpy: jest.SpyInstance;
beforeAll(() => {
  consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
});

afterAll(() => {
  consoleErrorSpy.mockRestore();
});

describe('ScenarioPickerModal', () => {
  const mockOnClose = jest.fn();
  const mockOnSelectScenario = jest.fn();

  const mockCuratedScenarios: LoadableScenario[] = [
    createMockScenario('curated-1', 'Ring Placement Tutorial', 'basics'),
    createMockScenario('curated-2', 'Movement Basics', 'basics'),
  ];

  const mockVectorScenarios: LoadableScenario[] = [
    createMockScenario('vector-1', 'Capture Test', 'capture'),
    createMockScenario('vector-2', 'Line Formation Test', 'line'),
  ];

  const mockCustomScenarios: LoadableScenario[] = [
    createMockScenario('custom-1', 'My Saved Game', 'custom'),
  ];

  beforeEach(() => {
    jest.clearAllMocks();
    mockLoadCuratedScenarios.mockResolvedValue(mockCuratedScenarios);
    mockLoadVectorScenarios.mockResolvedValue(mockVectorScenarios);
    mockLoadCustomScenarios.mockReturnValue(mockCustomScenarios);
    mockDeleteCustomScenario.mockReturnValue(true);
    mockFilterScenarios.mockImplementation((scenarios) => scenarios);
  });

  const renderOpenModal = async (
    props: Partial<ScenarioPickerModalProps> = {},
    options?: { waitForLoad?: boolean }
  ) => {
    const waitForLoad = options?.waitForLoad ?? true;
    let utils: ReturnType<typeof render> | undefined;

    await act(async () => {
      utils = render(
        <ScenarioPickerModal
          isOpen={true}
          onClose={mockOnClose}
          onSelectScenario={mockOnSelectScenario}
          {...props}
        />
      );
    });

    if (waitForLoad) {
      await waitFor(() => expect(mockLoadCuratedScenarios).toHaveBeenCalled());
      await waitFor(() => expect(mockLoadVectorScenarios).toHaveBeenCalled());
      await waitFor(() => expect(screen.getByRole('dialog')).toBeInTheDocument());
    }

    return { user: userEvent.setup(), ...(utils as ReturnType<typeof render>) };
  };

  describe('visibility', () => {
    it('should not render when isOpen is false', () => {
      render(
        <ScenarioPickerModal
          isOpen={false}
          onClose={mockOnClose}
          onSelectScenario={mockOnSelectScenario}
        />
      );

      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    });

    it('should render when isOpen is true', async () => {
      await renderOpenModal();
      expect(screen.getByRole('dialog')).toBeInTheDocument();
    });
  });

  describe('header and controls', () => {
    it('should display the title', async () => {
      await renderOpenModal();
      expect(screen.getByText('Load Scenario')).toBeInTheDocument();
    });

    it('should have close button', async () => {
      await renderOpenModal();
      expect(screen.getByRole('button', { name: 'Close' })).toBeInTheDocument();
    });

    it('should call onClose when close button is clicked', async () => {
      const { user } = await renderOpenModal();

      await user.click(screen.getByRole('button', { name: 'Close' }));
      expect(mockOnClose).toHaveBeenCalled();
    });
  });

  describe('tabs', () => {
    it('should display all three tabs', async () => {
      await renderOpenModal();

      await waitFor(() => {
        expect(screen.getByText(/Learning \(Rules \/ FAQ\)/)).toBeInTheDocument();
        expect(screen.getByText(/Test Scenarios/)).toBeInTheDocument();
        expect(screen.getByText(/My Scenarios/)).toBeInTheDocument();
      });
    });

    it('should display scenario counts in tabs', async () => {
      await renderOpenModal();

      await waitFor(() => {
        // The count appears in the tab text - check for the full tab text
        const curatedTab = screen.getByText(/Learning \(Rules \/ FAQ\)/);
        expect(curatedTab.closest('button')).toHaveTextContent('(2)');
      });
    });

    it('should switch tabs when clicked', async () => {
      const { user } = await renderOpenModal();

      await user.click(screen.getByText(/Test Scenarios/));

      // Vector scenarios should now be visible
      await waitFor(() => {
        expect(screen.getByText('Capture Test')).toBeInTheDocument();
      });
    });
  });

  describe('loading state', () => {
    it.each(['learning', 'vectors'])(
      'opens the ready catalog while %s is still downloading',
      async (slow) => {
        const learning = slow === 'learning';
        const delayed = learning ? mockLoadCuratedScenarios : mockLoadVectorScenarios;
        const ready = learning ? mockVectorScenarios : mockCuratedScenarios;
        let finish!: () => void;
        delayed.mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () => resolve(learning ? mockCuratedScenarios : mockVectorScenarios);
          })
        );
        const { user } = await renderOpenModal();
        const learn = screen.getByRole('button', { name: /Learning/ });
        const vectors = screen.getByRole('button', { name: /Test Scenarios/ });
        await user.click(learning ? learn : vectors);
        expect(screen.getByText('Loading scenarios...')).toBeVisible();
        await user.click(learning ? vectors : learn);
        expect(screen.getByText(ready[0].name)).toBeVisible();
        expect(screen.queryByText('Loading scenarios...')).toBeNull();
        expect(learning ? learn : vectors).not.toHaveTextContent('(0)');
        const first = screen.getAllByRole('button', { name: 'Load' })[0];
        first.focus();
        await act(async () => finish());
        expect(first).toHaveFocus();
        expect(learning ? learn : vectors).toHaveTextContent('(2)');
        await user.click(first);
        expect(mockOnSelectScenario).toHaveBeenCalledWith(ready[0]);
      }
    );

    it('keeps working lessons after a rejected test catalog', async () => {
      mockLoadVectorScenarios.mockRejectedValueOnce(new Error('offline'));
      await renderOpenModal();
      expect(screen.getByText('Failed to load scenarios')).toBeVisible();
      expect(screen.getByText('Ring Placement Tutorial')).toBeVisible();
    });

    it('allows loading a device save while the scenario catalog is pending', async () => {
      mockLoadCuratedScenarios.mockReturnValueOnce(new Promise(() => {}));
      const { user } = await renderOpenModal();
      await user.click(screen.getByText(/My Scenarios/));
      expect(screen.getByText('My Saved Game')).toBeVisible();
      await user.click(screen.getByRole('button', { name: 'Load' }));
      expect(mockOnSelectScenario).toHaveBeenCalledWith(mockCustomScenarios[0]);
    });

    it.each([
      ['missing position', { state: null }, /invalid saved position/i],
      ['wrong seat count', { playerCount: 3 }, /player numbers/i],
    ] as const)(
      'keeps previews and the other saves after a bad load (%s)',
      async (_, damage, reason) => {
        const storage = jest.requireActual<typeof scenarioLoader>(
          '../../../src/client/sandbox/scenarioLoader'
        );
        const broken = { ...mockCustomScenarios[0], ...damage };
        const backup = createMockScenario('backup', 'Healthy save');
        const bytes = JSON.stringify([broken, backup]);
        localStorage.setItem(CUSTOM_SCENARIOS_STORAGE_KEY, bytes);
        try {
          mockLoadCustomScenarios.mockImplementationOnce(storage.loadCustomScenarios);
          const imported = createMockScenario('imported', 'Local study');
          mockReadPreview.mockResolvedValueOnce(preview(imported));
          const { user, baseElement } = await renderOpenModal({ developerToolsEnabled: true });
          await user.click(screen.getByText(/My Scenarios/));
          const input = baseElement.querySelector<HTMLInputElement>('input[type="file"]');
          if (!input) throw new Error('Missing scenario file input');
          await user.upload(input, new File(['{}'], 'study.json', { type: 'application/json' }));
          expect(await screen.findByText('Local study')).toBeVisible();
          const [previewLoad, badLoad] = screen.getAllByRole('button', { name: 'Load' });
          await user.click(badLoad);
          expect(mockOnClose).not.toHaveBeenCalled();
          expect(mockOnSelectScenario).not.toHaveBeenCalled();
          expect(badLoad).toHaveFocus();
          expect(screen.getByRole('alert')).toHaveTextContent(reason);
          expect(screen.getByText('Healthy save')).toBeVisible();
          expect(localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY)).toBe(bytes);
          await user.click(previewLoad);
          expect(mockOnSelectScenario).toHaveBeenCalledWith(imported);
          expect(mockOnClose).toHaveBeenCalledTimes(1);
        } finally {
          localStorage.removeItem(CUSTOM_SCENARIOS_STORAGE_KEY);
        }
      }
    );

    it('keeps the imported card when the catalog arrives later', async () => {
      let finish!: (scenarios: LoadableScenario[]) => void;
      mockLoadCuratedScenarios.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = resolve;
        })
      );
      const imported = createMockScenario('imported', 'Local study');
      mockReadPreview.mockResolvedValueOnce(preview(imported));
      const { user, baseElement } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      const input = baseElement.querySelector<HTMLInputElement>('input[type="file"]');
      if (!input) throw new Error('Missing scenario file input');
      await act(async () => {
        fireEvent.change(input, {
          target: { files: [new File(['{}'], 'study.json')] },
        });
      });
      await act(async () => finish(mockCuratedScenarios));
      expect(screen.getByText('Local study')).toBeVisible();
      expect(screen.getByText('My Saved Game')).toBeVisible();
    });

    it.each(['resolve', 'reject'])(
      'ignores an older catalog after reopening (%s)',
      async (outcome) => {
        let finish!: () => void;
        mockLoadCuratedScenarios.mockReturnValueOnce(
          new Promise((resolve, reject) => {
            finish = () => (outcome === 'resolve' ? resolve([]) : reject(new Error('old catalog')));
          })
        );
        const { rerender } = await renderOpenModal();
        const picker = (isOpen: boolean) => (
          <ScenarioPickerModal
            isOpen={isOpen}
            onClose={mockOnClose}
            onSelectScenario={mockOnSelectScenario}
          />
        );
        rerender(picker(false));
        rerender(picker(true));
        expect(await screen.findByText('Ring Placement Tutorial')).toBeVisible();
        await act(async () => finish());
        expect(screen.queryByText('Failed to load scenarios')).toBeNull();
        expect(screen.getByText('Ring Placement Tutorial')).toBeVisible();
      }
    );

    it('should show loading state while scenarios load', async () => {
      // Make loading slow
      mockLoadCuratedScenarios.mockImplementation(() => new Promise(() => {}));

      await renderOpenModal({}, { waitForLoad: false });

      expect(screen.getByText('Loading scenarios...')).toBeInTheDocument();
    });
  });

  describe('scenario list', () => {
    it('marks the positions that use the classic rules', async () => {
      const standard = createMockScenario('standard', 'New Rules');
      standard.state = {
        rulesOptions: { scoring: 'multiplier', pointsTarget: 48 },
      } as typeof standard.state;
      mockLoadCuratedScenarios.mockResolvedValue([
        standard,
        createMockScenario('classic', 'Old Rules'),
      ]);
      await renderOpenModal();

      expect(screen.getByText('New Rules')).toBeInTheDocument();
      expect(screen.getByText('Old Rules')).toBeInTheDocument();
      expect(screen.getAllByText('Classic rules')).toHaveLength(1);
    });

    it('should display curated scenarios by default', async () => {
      await renderOpenModal();

      await waitFor(() => {
        expect(screen.getByText('Ring Placement Tutorial')).toBeInTheDocument();
        expect(screen.getByText('Movement Basics')).toBeInTheDocument();
      });
    });

    it('should display scenario description', async () => {
      await renderOpenModal();

      await waitFor(() => {
        expect(screen.getByText('Description for Ring Placement Tutorial')).toBeInTheDocument();
      });
    });

    it('should display Load button for each scenario', async () => {
      await renderOpenModal();

      await waitFor(() => {
        const loadButtons = screen.getAllByRole('button', { name: 'Load' });
        expect(loadButtons.length).toBe(2);
      });
    });

    it('should call onSelectScenario when Load is clicked', async () => {
      const { user } = await renderOpenModal();

      const loadButtons = screen.getAllByRole('button', { name: 'Load' });
      await user.click(loadButtons[0]);

      expect(mockOnSelectScenario).toHaveBeenCalledWith(mockCuratedScenarios[0]);
      expect(mockOnClose).toHaveBeenCalled();
    });
  });

  describe('search and filtering', () => {
    it('should display search input', async () => {
      await renderOpenModal();
      expect(screen.getByPlaceholderText('Search scenarios...')).toBeInTheDocument();
    });

    it('should display category filter', async () => {
      await renderOpenModal();
      expect(screen.getByRole('combobox')).toBeInTheDocument();
      expect(screen.getByText('All Categories')).toBeInTheDocument();
    });

    it.each(['saved', 'vectors', 'learning', 'onboarding'])(
      'removes every nonmatching card when positions share an ID (%s)',
      async (source) => {
        mockFilterScenarios.mockImplementation(
          jest.requireActual<typeof scenarioLoader>('../../../src/client/sandbox/scenarioLoader')
            .filterScenarios
        );
        const cards = [
          createMockScenario('shared', 'North attack'),
          createMockScenario('shared', 'South attack'),
          createMockScenario('other', 'Corner defence'),
        ].map((card) => ({ ...card, onboarding: source === 'onboarding' }));
        if (source === 'saved') mockLoadCustomScenarios.mockReturnValueOnce(cards);
        else if (source === 'vectors') mockLoadVectorScenarios.mockResolvedValueOnce(cards);
        else mockLoadCuratedScenarios.mockResolvedValueOnce(cards);

        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        if (source === 'saved') await user.click(screen.getByText(/My Scenarios/));
        if (source === 'vectors') await user.click(screen.getByText(/Test Scenarios/));
        expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(3);
        const search = screen.getByPlaceholderText('Search scenarios...');
        fireEvent.change(search, { target: { value: 'defence' } });
        expect(screen.queryByText('North attack')).toBeNull();
        expect(screen.queryByText('South attack')).toBeNull();
        expect(screen.getByText('Corner defence')).toBeVisible();
        expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(1);
        fireEvent.change(search, { target: { value: '' } });
        expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(3);
        fireEvent.change(search, { target: { value: 'south' } });
        if (source === 'saved') {
          await user.click(screen.getByRole('button', { name: 'Export' }));
          expect(mockExportScenarioToFile).toHaveBeenCalledWith(cards[1]);
        }
        await user.click(screen.getByRole('button', { name: 'Load' }));
        expect(mockOnSelectScenario).toHaveBeenCalledWith(cards[1]);
        expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
      }
    );

    it('keeps an export retry on the same visible save as its duplicate is filtered out', async () => {
      mockFilterScenarios.mockImplementation(
        jest.requireActual<typeof scenarioLoader>('../../../src/client/sandbox/scenarioLoader')
          .filterScenarios
      );
      const second = createMockScenario('shared', 'Southern line', 'capture');
      mockLoadCustomScenarios.mockReturnValueOnce([
        createMockScenario('shared', 'Northern line', 'basics'),
        second,
      ]);
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('blocked');
      });
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      await user.click(screen.getAllByRole('button', { name: 'Export' })[1]);
      expect(screen.getByText(/could not export/i)).toBeVisible();
      await user.selectOptions(screen.getByRole('combobox'), 'capture');
      expect(screen.queryByText('Northern line')).toBeNull();
      expect(screen.getByText(/could not export/i)).toBeVisible();
      await user.click(screen.getByRole('button', { name: 'Export' }));
      expect(mockExportScenarioToFile.mock.calls).toEqual([[second], [second]]);
      expect(screen.queryByText(/could not export/i)).toBeNull();
    });

    it('should call filterScenarios when search changes', async () => {
      const { user } = await renderOpenModal();

      const searchInput = screen.getByPlaceholderText('Search scenarios...');
      await user.type(searchInput, 'ring');

      await waitFor(() => {
        expect(mockFilterScenarios).toHaveBeenCalled();
      });
    });
  });

  describe('custom scenarios tab', () => {
    it('should display custom scenarios', async () => {
      const { user } = await renderOpenModal();

      await user.click(screen.getByText(/My Scenarios/));

      await waitFor(() => {
        expect(screen.getByText('My Saved Game')).toBeInTheDocument();
      });
    });

    it('should show Import JSON button on custom tab', async () => {
      const { user } = await renderOpenModal({ developerToolsEnabled: true });

      await user.click(screen.getByText(/My Scenarios/));

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Import JSON' })).toBeInTheDocument();
      });
    });

    it('keeps the clock and close button outside the scrollable controls and positions', async () => {
      const { user } = await renderOpenModal({
        developerToolsEnabled: true,
        notice: { reminder: 'Your live game clock is running.', timeLeft: 30200 },
      });
      await user.click(screen.getByText(/My Scenarios/));
      const region = screen.getByRole('region', { name: 'Scenarios and filters' });
      expect(region).toHaveClass('overflow-y-auto');
      expect(region).toHaveAttribute('tabindex', '0');
      expect(region).not.toContainElement(screen.getByRole('timer'));
      expect(region).not.toContainElement(screen.getByRole('button', { name: 'Close' }));
      expect(region).toContainElement(screen.getByPlaceholderText('Search scenarios...'));
      expect(region).toContainElement(screen.getByRole('button', { name: 'Import JSON' }));
      expect(region).toContainElement(screen.getByRole('button', { name: 'Load' }));
      region.focus();
      await user.keyboard('{Escape}');
      expect(mockOnClose).toHaveBeenCalledTimes(1);
    });

    it('keeps a stale save warning with its export even when an import fails', async () => {
      const original = createMockScenario('original', 'Corner play', 'custom');
      mockLoadCustomScenarios.mockReturnValueOnce([original]);
      mockDeleteCustomScenario.mockReturnValueOnce('changed');
      mockFilterScenarios.mockImplementation(
        jest.requireActual<typeof scenarioLoader>('../../../src/client/sandbox/scenarioLoader')
          .filterScenarios
      );
      const { user, fail } = await startImport();
      await user.click(screen.getByRole('button', { name: 'Delete' }));
      await user.click(screen.getByRole('button', { name: 'Delete position' }));
      await act(async () => fail());
      const region = screen.getByRole('region', { name: 'Scenarios and filters' });
      expect(region).toContainElement(screen.getByText('Earlier error'));
      const card = screen.getByRole('group', { name: /Corner play/ });
      const refresh = () => screen.getByRole('button', { name: 'Refresh saved positions' });
      expect(card).toContainElement(refresh());
      expect(card).toContainElement(screen.getByRole('button', { name: 'Export' }));
      await user.click(screen.getByRole('button', { name: 'Export' }));
      expect(mockExportScenarioToFile).toHaveBeenCalledWith(original);
      await user.type(screen.getByPlaceholderText('Search scenarios...'), 'filtered');
      expect(screen.queryByRole('button', { name: 'Export' })).toBeNull();
      expect(region).toContainElement(refresh());
      await user.click(refresh());
      expect(screen.getByPlaceholderText('Search scenarios...')).toHaveFocus();
      expect(screen.getByText('Earlier error')).toBeVisible();
      expect(screen.queryByText(/nothing was deleted/i)).toBeNull();
      expect(mockOnClose).not.toHaveBeenCalled();
    });

    async function startImport() {
      const view = await renderOpenModal({ developerToolsEnabled: true });
      await view.user.click(screen.getByText(/My Scenarios/));
      const input = view.baseElement.querySelector<HTMLInputElement>('input[type="file"]');
      if (!input) throw new Error('Missing scenario file input');
      let finish!: () => void;
      let fail!: () => void;
      const pending = new Promise<LoadableScenario>((resolve, reject) => {
        finish = () => resolve(createMockScenario('previous', 'Earlier file'));
        fail = () => reject(new Error('Earlier error'));
      });
      mockReadPreview.mockReturnValueOnce(pending.then(preview));
      const choose = (name: string) =>
        fireEvent.change(input, { target: { files: [new File(['{}'], name)] } });
      choose('old.json');
      return { ...view, finish, fail, choose };
    }

    it.each(['finish', 'fail'] as const)(
      'ignores a file from a closed picker (%s)',
      async (result) => {
        const view = await startImport();
        const picker = (isOpen: boolean) => (
          <ScenarioPickerModal
            isOpen={isOpen}
            developerToolsEnabled
            onClose={mockOnClose}
            onSelectScenario={mockOnSelectScenario}
          />
        );
        view.rerender(picker(false));
        view.rerender(picker(true));
        await view.user.click(screen.getByText(/Test Scenarios/));
        await act(async () => view[result]());
        expect(screen.getByText('Capture Test')).toBeVisible();
        expect(screen.queryByText('Earlier error')).toBeNull();
        await view.user.click(screen.getByText(/My Scenarios/));
        expect(screen.queryByText('Earlier file')).toBeNull();
      }
    );

    it('does not let a rejected import cover a newer selection', async () => {
      const { choose, fail } = await startImport();
      mockReadPreview.mockResolvedValueOnce(preview(createMockScenario('current', 'Latest file')));
      choose('new.json');
      expect(await screen.findByText('Latest file')).toBeVisible();
      await act(async () => fail());
      expect(screen.queryByText('Earlier error')).toBeNull();
    });

    it('keeps both successful imports when they finish in reverse order', async () => {
      const { choose, finish } = await startImport();
      mockReadPreview.mockResolvedValueOnce(preview(createMockScenario('latest', 'Latest file')));
      choose('new.json');
      expect(await screen.findByText('Latest file')).toBeVisible();
      await act(async () => finish());
      expect(screen.getByText('Earlier file')).toBeVisible();
      expect(screen.getByText('Latest file')).toBeVisible();
    });

    it('keeps a newer version when the earlier file shares its ID', async () => {
      const { choose, finish } = await startImport();
      mockReadPreview.mockResolvedValueOnce(
        preview(createMockScenario('previous', 'Revised file'))
      );
      choose('revised.json');
      expect(await screen.findByText('Revised file')).toBeVisible();
      await act(async () => finish());
      expect(screen.getByText('Revised file')).toBeVisible();
      expect(screen.queryByText('Earlier file')).toBeNull();
    });

    it('keeps the most recently chosen file first for Load when an older read finishes', async () => {
      const { user, choose, finish } = await startImport();
      const latest = createMockScenario('latest', 'Latest file');
      mockReadPreview.mockResolvedValueOnce(preview(latest));
      choose('latest.json');
      expect(await screen.findByText('Latest file')).toBeVisible();
      await act(async () => finish());
      expect(screen.getByText('Earlier file')).toBeVisible();
      await user.click(screen.getAllByRole('button', { name: 'Load' })[0]);
      expect(mockOnSelectScenario).toHaveBeenCalledWith(latest);
    });

    it('keeps a removed revision gone when the real importer gives the older file a new ID', async () => {
      const real = jest.requireActual<typeof statePersistence>(
        '../../../src/client/sandbox/statePersistence'
      );
      mockReadPreview
        .mockImplementationOnce(real.readScenarioPreview)
        .mockImplementationOnce(real.readScenarioPreview);
      const { user, baseElement } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      const input = baseElement.querySelector<HTMLInputElement>('input[type="file"]');
      if (!input) throw new Error('Missing scenario file input');
      const json = (name: string) =>
        JSON.stringify({
          kind: 'ringrift_sandbox_fixture_v1',
          boardType: 'square8',
          id: 'shared',
          name,
        });
      let finish!: (text: string) => void;
      const slow = new Promise<string>((resolve) => {
        finish = resolve;
      });
      fireEvent.change(input, { target: { files: [{ text: () => slow }] } });
      fireEvent.change(input, { target: { files: [{ text: async () => json('Revision') }] } });
      await screen.findByText('Revision');
      await user.click(screen.getByRole('button', { name: 'Remove' }));
      await act(async () => finish(json('Older copy')));
      expect(screen.queryByText('Older copy')).toBeNull();
      expect(screen.queryByRole('button', { name: 'Remove' })).toBeNull();
      expect(screen.getByText('My Saved Game')).toBeVisible();
    });

    it('does not restore a removed preview from an older read, but allows reimport', async () => {
      const { user, choose, finish } = await startImport();
      const revised = createMockScenario('previous', 'Revised file');
      mockReadPreview.mockResolvedValueOnce(preview(revised));
      choose('revised.json');
      expect(await screen.findByText('Revised file')).toBeVisible();
      await user.click(screen.getByRole('button', { name: 'Remove' }));
      await act(async () => finish());
      expect(screen.queryByText('Earlier file')).toBeNull();
      expect(screen.queryByText('Revised file')).toBeNull();
      expect(screen.getByText('My Saved Game')).toBeVisible();
      expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
      mockReadPreview.mockResolvedValueOnce(preview(revised));
      choose('revised.json');
      expect(await screen.findByText('Revised file')).toBeVisible();
    });

    it('applies a revision even when a different file was selected more recently', async () => {
      const { choose, finish } = await startImport();
      await act(async () => finish());
      let revise!: (scenario: LoadableScenario) => void;
      const revision = new Promise<LoadableScenario>((resolve) => {
        revise = resolve;
      });
      mockReadPreview
        .mockReturnValueOnce(revision.then(preview))
        .mockResolvedValueOnce(preview(createMockScenario('latest', 'Latest file')));
      choose('revised.json');
      choose('latest.json');
      expect(await screen.findByText('Latest file')).toBeVisible();
      await act(async () => revise(createMockScenario('previous', 'Revised file')));
      expect(screen.queryByText('Earlier file')).toBeNull();
      expect(screen.getByText('Revised file')).toBeVisible();
      expect(screen.getByText('Latest file')).toBeVisible();
    });

    it('leaves a different tab selected after a file finishes', async () => {
      const { user, finish } = await startImport();
      await user.click(screen.getByText(/Test Scenarios/));
      await act(async () => finish());
      expect(screen.getByText('Capture Test')).toBeVisible();
    });

    it('keeps a catalog warning after an import succeeds', async () => {
      mockLoadCuratedScenarios.mockRejectedValueOnce(new Error('catalog'));
      const { finish } = await startImport();
      await act(async () => finish());
      expect(screen.getByText('Earlier file')).toBeVisible();
      expect(screen.getByText('Failed to load scenarios')).toBeVisible();
    });

    it('clears a previous import error on successful retry', async () => {
      const { choose, fail } = await startImport();
      await act(async () => fail());
      expect(screen.getByText('Earlier error')).toBeVisible();
      mockReadPreview.mockResolvedValueOnce(
        preview(createMockScenario('corrected', 'Corrected file'))
      );
      choose('old.json');
      expect(await screen.findByText('Corrected file')).toBeVisible();
      expect(screen.queryByText('Earlier error')).toBeNull();
    });

    it('returns to search after a keyboard removal without targeting the device save', async () => {
      mockLoadCustomScenarios.mockReturnValueOnce([
        createMockScenario('previous', 'Saved copy', 'custom'),
      ]);
      const { user, finish } = await startImport();
      await act(async () => finish());
      screen.getByRole('button', { name: 'Remove' }).focus();
      await user.keyboard('{Enter}');
      expect(screen.getByPlaceholderText('Search scenarios...')).toHaveFocus();
      expect(screen.queryByText('Earlier file')).toBeNull();
      expect(screen.getByText('Saved copy')).toBeVisible();
      expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
      expect(mockOnSelectScenario).not.toHaveBeenCalled();
    });

    it('identifies same-name saves on the card, its controls and the delete question', async () => {
      const name = 'Corners and lines at the edge of the board, alternative B';
      const square = { ...createMockScenario('a', name), description: 'North' };
      const hex = {
        ...createMockScenario('b', name),
        description: 'South',
        boardType: 'hex8' as const,
      };
      const other = { ...hex, id: 'c', createdAt: 'unknown' };
      mockLoadCustomScenarios.mockReturnValueOnce([square, hex, other]);
      mockFilterScenarios.mockImplementation(
        jest.requireActual<typeof scenarioLoader>('../../../src/client/sandbox/scenarioLoader')
          .filterScenarios
      );
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      expect(screen.getAllByRole('heading', { name })).toHaveLength(3);
      expect(screen.getByText(/Device save 2/)).toHaveTextContent(
        new Date(hex.createdAt).toLocaleString()
      );
      expect(screen.getByText(/Device save 3/)).toHaveTextContent(/^Device save 3$/);
      expect(screen.getAllByRole('button', { name: 'Delete' })[0]).toHaveAccessibleDescription(
        /alternative B.*Device save 1.*square8/
      );
      fireEvent.change(screen.getByPlaceholderText('Search scenarios...'), {
        target: { value: 'South' },
      });
      for (const action of ['Load', 'Export', 'Delete']) {
        const buttons = screen.getAllByRole('button', { name: action });
        expect(buttons).toHaveLength(2);
        expect(buttons[0]).toHaveAccessibleDescription(/alternative B.*Device save 2.*hex8/);
        expect(buttons[1]).toHaveAccessibleDescription(/alternative B.*Device save 3.*hex8/);
      }
      await user.click(screen.getAllByRole('button', { name: 'Delete' })[0]);
      const prompt = screen.getByRole('alertdialog');
      expect(prompt).toHaveAccessibleDescription(/alternative B.*Device save 2.*hex8/);
      expect(prompt).not.toHaveAccessibleDescription(/square8|Device save 3/);
      expect(screen.getByRole('button', { name: 'Keep position' })).toHaveFocus();
      await user.keyboard('{Escape}');
      expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
    });

    it('distinguishes an imported preview from its namesake on the device', async () => {
      mockLoadCustomScenarios.mockReturnValueOnce([
        createMockScenario('previous', 'Earlier file', 'custom'),
      ]);
      const { user, finish } = await startImport();
      await act(async () => finish());
      const exports = screen.getAllByRole('button', { name: 'Export' });
      expect(exports[0]).toHaveAccessibleDescription(/Earlier file.*Not saved/);
      expect(exports[1]).toHaveAccessibleDescription(/Earlier file.*Device save 1/);
      const remove = screen.getByRole('button', { name: 'Remove' });
      expect(remove).toHaveAccessibleDescription(/Earlier file.*Not saved/);
      await user.click(remove);
      expect(screen.queryByRole('alertdialog')).toBeNull();
      expect(screen.getByRole('button', { name: 'Delete' })).toHaveAccessibleDescription(
        /Device save 1/
      );
      expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
    });

    it('protects the only device save when Export fails and Delete is pressed', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const original = JSON.stringify(mockCustomScenarios);
      localStorage.setItem(key, original);
      try {
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
        mockExportScenarioToFile.mockImplementationOnce(() => {
          throw new Error('Download blocked');
        });
        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        await user.click(screen.getByText(/My Scenarios/));
        await user.click(screen.getByRole('button', { name: 'Export' }));
        const remove = screen.getByRole('button', { name: 'Delete' });
        await user.click(remove);
        expect(storage.loadCustomScenarios().map((card) => card.name)).toEqual(['My Saved Game']);
        const question = screen.getByRole('alertdialog', { name: 'Delete saved position?' });
        expect(question).toHaveAccessibleDescription(/My Saved Game.*export failed/i);
        expect(screen.getByRole('button', { name: 'Keep position' })).toHaveFocus();
        await user.keyboard('{Escape}');
        expect(question).not.toBeInTheDocument();
        expect(remove).toHaveFocus();
        expect(mockOnClose).not.toHaveBeenCalled();
        expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
        expect(localStorage.getItem(key)).toBe(original);
        await user.click(screen.getByRole('button', { name: 'Export' }));
        expect(mockExportScenarioToFile).toHaveBeenLastCalledWith(mockCustomScenarios[0]);
        await user.click(remove);
        expect(screen.getByRole('alertdialog')).not.toHaveTextContent(/export failed/i);
        await user.click(screen.getByRole('button', { name: 'Keep position' }));
        expect(localStorage.getItem(key)).toBe(original);
      } finally {
        localStorage.removeItem(key);
      }
    });

    it('requires deliberate confirmation and rechecks the save if it changed while deciding', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      localStorage.setItem(key, JSON.stringify(mockCustomScenarios));
      try {
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        await user.click(screen.getByText(/My Scenarios/));
        const remove = screen.getByRole('button', { name: 'Delete' });
        remove.focus();
        await user.keyboard('{Enter}');
        expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
        expect(screen.getByRole('button', { name: 'Keep position' })).toHaveFocus();
        await user.tab();
        const confirm = screen.getByRole('button', { name: 'Delete position' });
        expect(confirm).toHaveFocus();
        for (const activationKey of ['Enter', ' ']) {
          expect(fireEvent.keyDown(confirm, { key: activationKey, repeat: true })).toBe(false);
          expect(fireEvent.keyDown(confirm, { key: activationKey })).toBe(true);
        }
        const replacement = JSON.stringify([{ ...mockCustomScenarios[0], name: 'New copy' }]);
        localStorage.setItem(key, replacement);
        await user.click(confirm);
        expect(screen.getByRole('alert')).toHaveTextContent(/nothing was deleted/i);
        expect(remove).toHaveFocus();
        expect(mockDeleteCustomScenario).toHaveBeenCalledTimes(1);
        expect(localStorage.getItem(key)).toBe(replacement);
      } finally {
        localStorage.removeItem(key);
      }
    });

    it('forgets an unconfirmed deletion when the picker closes', async () => {
      const { user, rerender } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      await user.click(screen.getByRole('button', { name: 'Delete' }));
      expect(screen.getByRole('alertdialog')).toBeVisible();
      const picker = (isOpen: boolean) => (
        <ScenarioPickerModal
          isOpen={isOpen}
          onClose={mockOnClose}
          onSelectScenario={mockOnSelectScenario}
          developerToolsEnabled
        />
      );
      rerender(picker(false));
      await act(async () => rerender(picker(true)));
      expect(screen.queryByRole('alertdialog')).toBeNull();
      expect(screen.getByText('My Saved Game')).toBeVisible();
      expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
    });

    async function deleteSavedPosition(user: ReturnType<typeof userEvent.setup>, index = 0) {
      await user.click(screen.getAllByRole('button', { name: 'Delete' })[index]);
      await user.click(screen.getByRole('button', { name: 'Delete position' }));
    }

    it('keeps a failed Delete focused until a deliberate retry succeeds', async () => {
      const other = createMockScenario('other', 'Second save', 'custom');
      mockLoadCustomScenarios.mockReturnValueOnce([...mockCustomScenarios, other]);
      mockDeleteCustomScenario.mockReturnValueOnce(false);
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      const first = screen.getAllByRole('button', { name: 'Delete' })[0];
      first.focus();
      await user.keyboard('{Enter}');
      expect(screen.getByRole('button', { name: 'Keep position' })).toHaveFocus();
      await user.tab();
      await user.keyboard('{Enter}');
      expect(first).toHaveFocus();
      expect(screen.getByText(/could not delete/i)).toBeVisible();
      expect(fireEvent.keyDown(first, { key: 'Enter', repeat: true })).toBe(false);
      expect(mockDeleteCustomScenario).toHaveBeenCalledTimes(1);
      await user.keyboard('{Enter}');
      expect(screen.getByRole('button', { name: 'Keep position' })).toHaveFocus();
      await user.tab();
      await user.keyboard('{Enter}');
      expect(mockDeleteCustomScenario.mock.calls).toEqual([
        [mockCustomScenarios[0]],
        [mockCustomScenarios[0]],
      ]);
      expect(screen.getByPlaceholderText('Search scenarios...')).toHaveFocus();
      expect(screen.getByText('Second save')).toBeVisible();
      expect(screen.queryByText('My Saved Game')).toBeNull();
    });

    it('does not redirect focus from an unrelated control on a pointer removal', async () => {
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      const filter = screen.getByRole('combobox');
      filter.focus();
      fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
      fireEvent.click(screen.getByRole('button', { name: 'Delete position' }));
      expect(screen.queryByText('My Saved Game')).toBeNull();
      expect(filter).toHaveFocus();
    });

    it('blocks a held Enter on Export but leaves search and fresh presses alone', async () => {
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      const button = screen.getByRole('button', { name: 'Export' });
      const held = { key: 'Enter', repeat: true };
      expect(fireEvent.keyDown(screen.getByPlaceholderText('Search scenarios...'), held)).toBe(
        true
      );
      expect(fireEvent.keyDown(button, { ...held, isComposing: true })).toBe(true);
      expect(fireEvent.keyDown(button, { ...held, key: 'Tab' })).toBe(true);
      button.focus();
      await user.keyboard('{Enter}');
      expect(fireEvent.keyDown(button, held)).toBe(false);
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(1);
      await user.keyboard('{Enter}');
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(2);
    });

    it('removes an imported preview without deleting the save with the same ID', async () => {
      mockLoadCustomScenarios.mockReturnValueOnce([
        createMockScenario('previous', 'Saved copy', 'custom'),
      ]);
      const { user, finish } = await startImport();
      await act(async () => finish());
      expect(screen.getByText('Earlier file')).toBeVisible();
      expect(screen.getByText('Saved copy')).toBeVisible();
      expect(screen.getByText(/not saved/i)).toBeVisible();
      expect(screen.getByText(/My Scenarios/)).toHaveTextContent('(2)');
      await user.click(screen.getByRole('button', { name: 'Remove' }));
      expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
      expect(screen.queryByText('Earlier file')).toBeNull();
      expect(screen.getByText('Saved copy')).toBeVisible();
      expect(screen.getByText(/My Scenarios/)).toHaveTextContent('(1)');
      await deleteSavedPosition(user);
      expect(mockDeleteCustomScenario).toHaveBeenCalledWith(
        expect.objectContaining({ id: 'previous', name: 'Saved copy' })
      );
    });

    it('does not require a storage write to discard a temporary file', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
      const { user, finish } = await startImport();
      await act(async () => finish());
      const actions = screen.getAllByRole('button', { name: /Delete|Remove/ });
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      localStorage.setItem(key, '[broken');
      try {
        await user.click(actions[0]);
        expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
        expect(localStorage.getItem(key)).toBe('[broken');
        expect(screen.queryByText('Earlier file')).toBeNull();
        expect(screen.getByText('My Saved Game')).toBeVisible();
      } finally {
        localStorage.removeItem(key);
      }
    });

    it.each(['finish', 'fail'] as const)(
      'resets filters only on import success (%s)',
      async (outcome) => {
        mockFilterScenarios.mockImplementation(
          jest.requireActual<typeof scenarioLoader>('../../../src/client/sandbox/scenarioLoader')
            .filterScenarios
        );
        const { user, finish, fail } = await startImport();
        const query = screen.getByPlaceholderText('Search scenarios...');
        const category = screen.getByRole('combobox');
        await user.type(query, 'no-cards');
        await user.selectOptions(category, 'capture');
        await act(async () => (outcome === 'finish' ? finish() : fail()));
        if (outcome === 'finish') {
          expect(query).toHaveValue('');
          expect(category).toHaveValue('all');
          expect(screen.getByText('Earlier file')).toBeVisible();
        } else {
          expect(query).toHaveValue('no-cards');
          expect(category).toHaveValue('capture');
        }
      }
    );

    it.each([/My Scenarios/, /Learning/])(
      'distinguishes filtered %s cards from an empty list',
      async (tab) => {
        mockFilterScenarios.mockImplementation(
          jest.requireActual<typeof scenarioLoader>('../../../src/client/sandbox/scenarioLoader')
            .filterScenarios
        );
        const { user } = await renderOpenModal();
        await user.click(screen.getByRole('button', { name: tab }));
        await user.type(screen.getByPlaceholderText('Search scenarios...'), 'no-cards');
        expect(screen.getByText('No scenarios match your filters.')).toBeVisible();
      }
    );

    it('drops temporary previews when reopened and keeps device saves', async () => {
      const { rerender, finish } = await startImport();
      await act(async () => finish());
      expect(screen.getByText('Earlier file')).toBeVisible();
      const picker = (isOpen: boolean) => (
        <ScenarioPickerModal
          isOpen={isOpen}
          developerToolsEnabled
          onClose={mockOnClose}
          onSelectScenario={mockOnSelectScenario}
        />
      );
      rerender(picker(false));
      rerender(picker(true));
      expect(await screen.findByText('My Saved Game')).toBeVisible();
      expect(screen.queryByText('Earlier file')).toBeNull();
      expect(screen.queryByText(/not saved/i)).toBeNull();
    });

    it('should show Delete button for custom scenarios', async () => {
      const { user } = await renderOpenModal({ developerToolsEnabled: true });

      await user.click(screen.getByText(/My Scenarios/));

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Delete' })).toBeInTheDocument();
      });
    });

    it('should show Export button for custom scenarios', async () => {
      const { user } = await renderOpenModal({ developerToolsEnabled: true });

      await user.click(screen.getByText(/My Scenarios/));

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Export' })).toBeInTheDocument();
      });
    });

    it.each(['access denied', 'truncated list', 'unreadable card', 'mixed list'])(
      'keeps device load failures distinct from an empty list and retries in place (%s)',
      async (reason) => {
        const storage = jest.requireActual<typeof scenarioLoader>(
          '../../../src/client/sandbox/scenarioLoader'
        );
        const key = CUSTOM_SCENARIOS_STORAGE_KEY;
        const original = JSON.stringify(mockCustomScenarios);
        const raw =
          reason === 'access denied'
            ? original
            : reason === 'truncated list'
              ? original.slice(0, -1)
              : JSON.stringify(reason === 'mixed list' ? [null, ...mockCustomScenarios] : [null]);
        const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
        const read = Storage.prototype.getItem;
        const get = jest.spyOn(Storage.prototype, 'getItem');
        try {
          localStorage.setItem(key, raw);
          if (reason === 'access denied') {
            get.mockImplementation(function (this: Storage, name) {
              if (name === key) throw new Error('denied');
              return read.call(this, name);
            });
          }
          mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
          const { user, finish } = await startImport();
          expect(screen.queryByText(/No saved scenarios yet/i)).not.toBeInTheDocument();
          expect(screen.getByRole('alert')).toHaveTextContent(/could not read/i);
          expect(read.call(localStorage, key)).toBe(raw);
          if (reason === 'mixed list') expect(screen.getByText('My Saved Game')).toBeVisible();
          await act(async () => finish());
          const retry = screen.getByRole('button', { name: /retry device saves/i });
          retry.focus();
          await user.keyboard('{Enter}');
          expect(retry).toHaveFocus();
          expect(screen.getByRole('alert')).toHaveTextContent(/could not read/i);
          await user.click(screen.getByText(/Learning \(Rules/));
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
          await user.click(screen.getByText(/My Scenarios/));
          get.mockImplementation(read);
          localStorage.setItem(key, original);
          screen.getByRole('button', { name: /retry device saves/i }).focus();
          await user.keyboard('{Enter}');
          expect(screen.getByPlaceholderText('Search scenarios...')).toHaveFocus();
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
          expect(screen.getByText('My Saved Game')).toBeVisible();
          expect(screen.getByText('Earlier file')).toBeVisible();
          expect(localStorage.getItem(key)).toBe(original);
          expect(mockLoadCuratedScenarios).toHaveBeenCalledTimes(1);
          expect(mockLoadVectorScenarios).toHaveBeenCalledTimes(1);
        } finally {
          get.mockRestore();
          warn.mockRestore();
          localStorage.removeItem(key);
        }
      }
    );

    it('keeps recovery downloads behind the same developer controls as other exports', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
      try {
        localStorage.setItem(key, '[{"name":"Original board"');
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        const { user } = await renderOpenModal();
        await user.click(screen.getByText(/My Scenarios/));
        expect(screen.getByRole('alert')).toHaveTextContent(/developer tools/i);
        expect(screen.queryByText(/Original board/)).toBeNull();
        expect(screen.queryByText('Download damaged list')).toBeNull();
        expect(statePersistence.exportDamagedScenarioList).not.toHaveBeenCalled();
      } finally {
        localStorage.removeItem(key);
        warn.mockRestore();
      }
    });

    it('offers the original damaged list without including later saves or loading a game', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const download = statePersistence.exportDamagedScenarioList as jest.Mock;
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const raw = JSON.stringify(mockCustomScenarios).slice(0, -1);
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
      try {
        localStorage.setItem(key, raw);
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        await user.click(screen.getByText(/My Scenarios/));
        expect(download).not.toHaveBeenCalled();
        const exportOld = () => screen.getByRole('button', { name: 'Download damaged list' });
        await user.click(exportOld());
        expect(fireEvent.keyDown(exportOld(), { key: 'Enter', repeat: true })).toBe(false);
        expect(download).toHaveBeenCalledWith(raw);
        expect(localStorage.getItem(key)).toBe(raw);

        storage.saveCustomScenario(createMockScenario('new', 'Fresh board', 'custom'));
        const saved = localStorage.getItem(key);
        await user.click(screen.getByRole('button', { name: /retry device saves/i }));
        expect(screen.getByText('Fresh board')).toBeVisible();
        expect(screen.queryByText('My Saved Game')).toBeNull();
        download.mockImplementationOnce(() => {
          throw new Error('Blocked');
        });
        await user.click(exportOld());
        expect(screen.getByText(/could not download the damaged list/i)).toBeVisible();
        await user.click(exportOld());
        expect(download.mock.calls).toEqual([[raw], [raw], [raw]]);
        expect(screen.queryByText(/could not download the damaged list/i)).toBeNull();
        expect(mockOnSelectScenario).not.toHaveBeenCalled();
        expect(localStorage.getItem(key)).toBe(saved);

        localStorage.setItem(key, JSON.stringify(mockCustomScenarios));
        await user.click(screen.getByRole('button', { name: /retry device saves/i }));
        expect(screen.queryByText('Download damaged list')).toBeNull();
        expect(screen.getByText('My Saved Game')).toBeVisible();
      } finally {
        localStorage.removeItem(key);
        warn.mockRestore();
      }
    });

    it.each<[string, Record<string, unknown>]>([
      ['a different board under the same label', { state: { currentPlayer: 2 } }],
      ['a revised description', { description: 'Try the other direction' }],
      ['different opening history', { opening: { currentPlayer: 2 } }],
      ['a now unreadable card', { tags: null }],
    ])('keeps a replacement with the same ID when Delete sees %s', async (_case, patch) => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const stored = mockCustomScenarios[0];
      const newer = JSON.stringify([{ ...stored, ...patch }]);
      const write = jest.spyOn(Storage.prototype, 'setItem');
      try {
        localStorage.setItem(key, JSON.stringify([stored]));
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        await user.click(screen.getByText(/My Scenarios/));
        localStorage.setItem(key, newer);
        write.mockClear();
        await deleteSavedPosition(user);
        expect(write).not.toHaveBeenCalled();
        expect(localStorage.getItem(key)).toBe(newer);
        expect(screen.getByRole('alert')).toHaveTextContent(/nothing was deleted/i);
        await user.click(screen.getByRole('button', { name: 'Export' }));
        expect(mockExportScenarioToFile).toHaveBeenCalledWith(expect.objectContaining(stored));
        await user.click(screen.getByRole('button', { name: 'Refresh saved positions' }));
        expect(screen.queryByText(/nothing was deleted/i)).toBeNull();
        expect(mockLoadCuratedScenarios).toHaveBeenCalledTimes(1);
        expect(mockLoadVectorScenarios).toHaveBeenCalledTimes(1);
        if ('tags' in patch) {
          expect(screen.getByRole('alert')).toHaveTextContent(/could not read/i);
          expect(screen.queryByRole('button', { name: 'Delete' })).toBeNull();
        } else {
          await user.click(screen.getByRole('button', { name: 'Export' }));
          expect(mockExportScenarioToFile).toHaveBeenLastCalledWith(expect.objectContaining(patch));
          await deleteSavedPosition(user);
          expect(storage.loadCustomScenarios()).toEqual([]);
        }
      } finally {
        write.mockRestore();
        localStorage.removeItem(key);
      }
    });

    it('explains the shared ID for either duplicate and keeps both positions exportable', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const positions = [mockCustomScenarios[0], { ...mockCustomScenarios[0], name: 'A revision' }];
      const original = JSON.stringify(positions, null, 2);
      try {
        localStorage.setItem(key, original);
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        await user.click(screen.getByText(/My Scenarios/));
        for (const index of [1, 0]) {
          await deleteSavedPosition(user, index);
          expect(screen.getByRole('alert')).toHaveTextContent(positions[index].name);
          expect(screen.getByRole('alert')).toHaveTextContent(/same ID.*nothing was deleted/i);
          expect(localStorage.getItem(key)).toBe(original);
          await user.click(screen.getAllByRole('button', { name: 'Export' })[index]);
          expect(mockExportScenarioToFile).toHaveBeenLastCalledWith(
            expect.objectContaining(positions[index])
          );
        }
        // Another tab has since removed the revision. Deleting the unique
        // original must not hide our remaining chance to export that revision.
        localStorage.setItem(key, JSON.stringify([positions[0]]));
        await deleteSavedPosition(user, 0);
        expect(localStorage.getItem(key)).toBe('[]');
        expect(screen.queryByText('My Saved Game')).toBeNull();
        await user.click(screen.getByRole('button', { name: 'Export' }));
        expect(mockExportScenarioToFile).toHaveBeenLastCalledWith(
          expect.objectContaining(positions[1])
        );
      } finally {
        localStorage.removeItem(key);
      }
    });

    it('keeps a preview and lets the player export a card removed in another tab', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      try {
        localStorage.setItem(key, JSON.stringify(mockCustomScenarios));
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
        const { user, finish } = await startImport();
        await act(async () => finish());
        localStorage.removeItem(key);
        await deleteSavedPosition(user);
        expect(localStorage.getItem(key)).toBeNull();
        expect(screen.getByRole('alert')).toHaveTextContent('My Saved Game');
        await user.click(screen.getAllByRole('button', { name: 'Export' })[1]);
        expect(mockExportScenarioToFile).toHaveBeenCalledWith(
          expect.objectContaining(mockCustomScenarios[0])
        );
        screen.getByRole('button', { name: 'Refresh saved positions' }).focus();
        await user.keyboard('{Enter}');
        expect(screen.getByPlaceholderText('Search scenarios...')).toHaveFocus();
        expect(screen.queryByText('My Saved Game')).toBeNull();
        expect(screen.getByText('Earlier file')).toBeVisible();
        expect(mockOnClose).not.toHaveBeenCalled();
      } finally {
        localStorage.removeItem(key);
      }
    });

    it('deletes only the chosen card after display repairs and an unrelated save', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const original = { ...mockCustomScenarios[0], description: null, tags: [false, 'legacy'] };
      const added = createMockScenario('second', 'Second position', 'custom');
      try {
        localStorage.setItem(key, JSON.stringify([original]));
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        await user.click(screen.getByText(/My Scenarios/));
        // This replacement renders identically because both descriptions need repair.
        const revised = JSON.stringify([added, { ...original, description: { old: 'Study' } }]);
        localStorage.setItem(key, revised);
        await deleteSavedPosition(user);
        expect(localStorage.getItem(key)).toBe(revised);
        expect(screen.getByRole('alert')).toHaveTextContent(/nothing was deleted/i);

        localStorage.setItem(key, JSON.stringify([added, original]));
        await deleteSavedPosition(user);
        expect(localStorage.getItem(key)).toBe(JSON.stringify([added]));
        expect(screen.queryByText(/nothing was deleted/i)).toBeNull();
        expect(screen.queryByText('My Saved Game')).toBeNull();
      } finally {
        localStorage.removeItem(key);
      }
    });

    it('corrupt delete keeps the real stored card and error until retry succeeds', async () => {
      const storage = jest.requireActual<typeof scenarioLoader>(
        '../../../src/client/sandbox/scenarioLoader'
      );
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const original = JSON.stringify(mockCustomScenarios);
      const truncated = original.slice(0, -1);
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
      try {
        localStorage.setItem(key, original);
        mockLoadCustomScenarios.mockImplementation(storage.loadCustomScenarios);
        mockDeleteCustomScenario.mockImplementation(storage.deleteCustomScenario);
        const { user } = await renderOpenModal({ developerToolsEnabled: true });
        await user.click(screen.getByText(/My Scenarios/));
        localStorage.setItem(key, truncated);
        await deleteSavedPosition(user);
        expect(localStorage.getItem(key)).toBe(truncated);
        expect(screen.getByText('My Saved Game')).toBeInTheDocument();
        expect(screen.getByText(/could not delete/i)).toBeInTheDocument();

        localStorage.setItem(key, original);
        await deleteSavedPosition(user);
        expect(storage.loadCustomScenarios()).toEqual([]);
        expect(screen.queryByText('My Saved Game')).not.toBeInTheDocument();
        expect(screen.queryByText(/could not delete/i)).not.toBeInTheDocument();
      } finally {
        localStorage.removeItem(key);
        warn.mockRestore();
      }
    });

    it('keeps the row visible after a scenario deletion failure and allows retry', async () => {
      mockDeleteCustomScenario.mockReturnValueOnce(false);
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      await deleteSavedPosition(user);
      expect(screen.getByText('My Saved Game')).toBeInTheDocument();
      expect(screen.getByText(/could not delete/i)).toBeInTheDocument();
      expect(mockOnClose).not.toHaveBeenCalled();

      await deleteSavedPosition(user);
      expect(mockDeleteCustomScenario.mock.calls).toEqual([
        [mockCustomScenarios[0]],
        [mockCustomScenarios[0]],
      ]);
      expect(screen.queryByText('My Saved Game')).not.toBeInTheDocument();
      expect(screen.queryByText(/could not delete/i)).not.toBeInTheDocument();
    });

    it('deletes the chosen position after confirmation', async () => {
      const { user } = await renderOpenModal({ developerToolsEnabled: true });

      await user.click(screen.getByText(/My Scenarios/));

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Delete' })).toBeInTheDocument();
      });

      await deleteSavedPosition(user);

      expect(mockDeleteCustomScenario).toHaveBeenCalledWith(mockCustomScenarios[0]);
      expect(screen.queryByText('My Saved Game')).not.toBeInTheDocument();
    });

    it('allows retrying an export on the same card without touching other saves', async () => {
      const extra = createMockScenario('other', 'Other position');
      mockLoadCustomScenarios.mockReturnValueOnce([...mockCustomScenarios, extra]);
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('private file details');
      });
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      const [first, second] = screen.getAllByRole('button', { name: 'Export' });
      await user.click(first);
      expect(screen.getByRole('alert')).toHaveTextContent(/could not export/i);
      expect(screen.queryByText(/private file details/)).toBeNull();
      expect(screen.getByText('My Saved Game')).toBeVisible();
      await user.click(second);
      expect(screen.getByRole('alert')).toHaveTextContent(/could not export/i);
      await user.click(first);
      expect(screen.queryByText(/could not export/i)).toBeNull();
      expect(mockExportScenarioToFile.mock.calls).toEqual([
        [mockCustomScenarios[0]],
        [extra],
        [mockCustomScenarios[0]],
      ]);
      expect(mockOnClose).not.toHaveBeenCalled();
      expect(mockDeleteCustomScenario).not.toHaveBeenCalled();
      expect(mockOnSelectScenario).not.toHaveBeenCalled();
    });

    it('returns to the same card after dismissing a failed export from the keyboard', async () => {
      const second = createMockScenario('other', 'Second save', 'custom');
      mockLoadCustomScenarios.mockReturnValueOnce([...mockCustomScenarios, second]);
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('Blocked');
      });
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      const button = screen.getAllByRole('button', { name: 'Export' })[1];
      button.focus();
      await user.keyboard('{Enter}');
      screen.getByRole('button', { name: 'Dismiss export error' }).focus();
      await user.keyboard('{Enter}');
      expect(button).toHaveFocus();
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(1);
      await user.keyboard('{Enter}');
      expect(mockExportScenarioToFile.mock.calls).toEqual([[second], [second]]);
      expect(mockOnSelectScenario).not.toHaveBeenCalled();
    });

    it('leaves focus on the next error until the last dismissal', async () => {
      const { user, fail } = await startImport();
      mockDeleteCustomScenario.mockReturnValueOnce(false);
      await deleteSavedPosition(user);
      await act(async () => fail());
      const dismiss = screen.getByRole('button', { name: 'Dismiss' });
      dismiss.focus();
      expect(screen.getByText('Earlier error')).toBeVisible();
      await user.keyboard('{Enter}');
      expect(screen.getByText(/could not delete/i)).toBeVisible();
      expect(dismiss).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(screen.getByPlaceholderText('Search scenarios...')).toHaveFocus();
      expect(mockDeleteCustomScenario).toHaveBeenCalledTimes(1);
    });

    it('keeps import and export failures independently visible and dismissible', async () => {
      const { user, fail } = await startImport();
      await act(async () => fail());
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('download blocked');
      });
      await user.click(screen.getByRole('button', { name: 'Export' }));
      expect(screen.getByText('Earlier error')).toBeVisible();
      expect(screen.getByText(/could not export/i)).toBeVisible();
      await user.click(screen.getByRole('button', { name: 'Dismiss export error' }));
      expect(screen.getByText('Earlier error')).toBeVisible();
      expect(screen.queryByText(/could not export/i)).toBeNull();
    });

    it('preserves a failed deletion when an export succeeds', async () => {
      mockDeleteCustomScenario.mockReturnValueOnce(false);
      const { user } = await renderOpenModal({ developerToolsEnabled: true });
      await user.click(screen.getByText(/My Scenarios/));
      await deleteSavedPosition(user);
      await user.click(screen.getByRole('button', { name: 'Export' }));
      expect(screen.getByText(/could not delete/i)).toBeVisible();
    });

    it('keeps a temporary preview usable after its export fails', async () => {
      mockLoadCustomScenarios.mockReturnValueOnce([createMockScenario('previous', 'Device save')]);
      const { user, finish } = await startImport();
      await act(async () => finish());
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('download blocked');
      });
      await user.click(screen.getAllByRole('button', { name: 'Export' })[0]);
      expect(screen.getByRole('alert')).toHaveTextContent(/could not export/i);
      expect(screen.getByText('Earlier file')).toBeVisible();
      expect(screen.getByText(/not saved/i)).toBeVisible();
      await user.click(screen.getAllByRole('button', { name: 'Export' })[0]);
      const preview = mockExportScenarioToFile.mock.calls[0][0];
      expect(preview.name).toBe('Earlier file');
      expect(mockExportScenarioToFile.mock.calls[1][0]).toBe(preview);
      expect(screen.getByText('Device save')).toBeVisible();
      await user.click(screen.getAllByRole('button', { name: 'Load' })[0]);
      expect(mockOnSelectScenario).toHaveBeenCalledWith(
        expect.objectContaining({ id: 'previous' })
      );
    });

    it('should call exportScenarioToFile when Export is clicked', async () => {
      const { user } = await renderOpenModal({ developerToolsEnabled: true });

      await user.click(screen.getByText(/My Scenarios/));

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Export' })).toBeInTheDocument();
      });

      await user.click(screen.getByRole('button', { name: 'Export' }));

      expect(mockExportScenarioToFile).toHaveBeenCalledWith(mockCustomScenarios[0]);
    });
  });

  describe('empty states', () => {
    it('should show empty message for custom tab when no custom scenarios', async () => {
      mockLoadCustomScenarios.mockReturnValue([]);
      const { user } = await renderOpenModal();

      await user.click(screen.getByText(/My Scenarios/));

      await waitFor(() => {
        expect(
          screen.getByText(/No saved scenarios yet. Save a game state or import a JSON file/)
        ).toBeInTheDocument();
      });
    });

    it('should show empty message for curated tab when no scenarios', async () => {
      mockLoadCuratedScenarios.mockResolvedValue([]);

      await renderOpenModal();

      await waitFor(() => {
        expect(screen.getByText('No curated scenarios available yet.')).toBeInTheDocument();
      });
    });
  });

  describe('error handling', () => {
    it('should show error when loading fails', async () => {
      mockLoadCuratedScenarios.mockRejectedValue(new Error('Network error'));

      await renderOpenModal();

      await waitFor(() => {
        expect(screen.getByText('Failed to load scenarios')).toBeInTheDocument();
      });
    });

    it('should allow dismissing error', async () => {
      mockLoadCuratedScenarios.mockRejectedValue(new Error('Network error'));
      const { user } = await renderOpenModal();
      expect(await screen.findByText('Failed to load scenarios')).toBeVisible();
      await user.click(screen.getByText('Dismiss'));
      expect(screen.queryByText('Failed to load scenarios')).not.toBeInTheDocument();
      expect(screen.getByPlaceholderText('Search scenarios...')).toHaveFocus();
    });

    it('preserves unrelated focus on a pointer dismissal', async () => {
      mockLoadCuratedScenarios.mockRejectedValue(new Error('Network error'));

      await renderOpenModal();

      await waitFor(() => {
        expect(screen.getByText('Failed to load scenarios')).toBeInTheDocument();
      });

      const filter = screen.getByRole('combobox');
      filter.focus();
      fireEvent.click(screen.getByText('Dismiss'));
      expect(filter).toHaveFocus();
      expect(screen.queryByText('Failed to load scenarios')).not.toBeInTheDocument();
    });
  });

  describe('keyboard interactions', () => {
    it('should close on Escape key press', async () => {
      await renderOpenModal();

      // The keydown handler is on the inner dialogRef div
      const dialogContent = screen.getByRole('dialog').querySelector('div')!;
      fireEvent.keyDown(dialogContent, { key: 'Escape' });

      expect(mockOnClose).toHaveBeenCalled();
    });
  });

  describe('accessibility', () => {
    it('should have aria-modal attribute', async () => {
      await renderOpenModal();

      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveAttribute('aria-modal', 'true');
    });

    it('should have aria-labelledby pointing to title', async () => {
      await renderOpenModal();

      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveAttribute('aria-labelledby', 'scenario-picker-title');

      const title = document.getElementById('scenario-picker-title');
      expect(title).toHaveTextContent('Load Scenario');
    });
  });
});
