import clsx from 'clsx';

export interface SwitchProps {
  id: string;
  label: string;
  description?: string | undefined;
  checked: boolean;
  disabled?: boolean | undefined;
  onChange: (checked: boolean) => void;
}

/**
 * A setting that is on or off, with its name beside it. The button is as large as
 * a finger needs; only the track inside it is drawn.
 */
export function Switch({ id, label, description, checked, disabled, onChange }: SwitchProps) {
  return (
    <div className={clsx('flex items-center justify-between gap-4', disabled && 'opacity-55')}>
      <div className="min-w-0">
        <label htmlFor={id} className="cursor-pointer font-medium">
          {label}
        </label>
        {description && (
          <p id={`${id}-description`} className="text-sm text-soft">
            {description}
          </p>
        )}
      </div>
      <button
        type="button"
        id={id}
        role="switch"
        aria-checked={checked}
        aria-describedby={description ? `${id}-description` : undefined}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className="grid min-h-11 min-w-12 shrink-0 cursor-pointer touch-manipulation place-items-center rounded-xl disabled:cursor-not-allowed"
      >
        <span
          aria-hidden="true"
          className={clsx(
            'flex h-7 w-12 items-center rounded-full border-2 px-0.5 transition-colors',
            checked ? 'border-accent bg-accent' : 'border-soft bg-transparent'
          )}
        >
          <span
            className={clsx(
              'h-5 w-5 rounded-full transition-transform',
              checked ? 'translate-x-5 bg-on-accent' : 'bg-soft'
            )}
          />
        </span>
      </button>
    </div>
  );
}
