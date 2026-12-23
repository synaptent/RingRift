import { getChoiceViewModelForType } from '../../../src/client/adapters/choiceViewModels';
import type { PlayerChoiceType } from '../../../src/shared/types/game';

describe('choiceViewModels edge cases', () => {
  it('returns fallback view model for Object.prototype keys instead of prototype methods', () => {
    for (const protoKey of ['toString', 'constructor', 'valueOf', '__proto__']) {
      const vm = getChoiceViewModelForType(protoKey as PlayerChoiceType);
      expect(vm.kind).toBe('other');
      expect(vm.copy.title).toBe('Decision Required');
      expect(vm.copy.shortLabel).toBe('Decision');
      expect(vm.timeout.showCountdown).toBe(true);
    }
  });

  it('falls back to Player when actingPlayerName is blank or whitespace in spectatorLabel', () => {
    const vm = getChoiceViewModelForType('line_order');
    expect(vm.copy.spectatorLabel({ actingPlayerName: '   ' })).toBe(
      'Player is choosing which line to score first'
    );
  });
});
