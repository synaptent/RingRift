import { BackgroundPicker, LookPicker, StackPicker } from './LookPicker';

export function ThemeSettingsPanel() {
  return (
    <div className="grid gap-4">
      <h3 className="text-lg font-bold">Appearance</h3>
      <LookPicker legend="Look" />
      <StackPicker />
      <BackgroundPicker />
    </div>
  );
}
