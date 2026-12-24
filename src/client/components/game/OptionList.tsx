export interface Option {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}

/** A short list of on and off settings. */
export function OptionList({ options }: { options: Option[] }) {
  return (
    <div className="grid">
      {options.map(({ label, checked, onChange }) => (
        <label key={label} className="flex min-h-11 cursor-pointer items-center gap-3 text-base">
          <input
            type="checkbox"
            className="h-5 w-5 shrink-0 accent-accent"
            checked={checked}
            onChange={(event) => onChange(event.target.checked)}
          />
          {label}
        </label>
      ))}
    </div>
  );
}
