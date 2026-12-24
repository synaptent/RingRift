import React from 'react';
import clsx from 'clsx';

export type StatusBannerVariant = 'error' | 'warning' | 'info' | 'success';

export interface StatusBannerProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: StatusBannerVariant;
  title?: string;
  icon?: React.ReactNode;
  actions?: React.ReactNode;
  role?: 'alert' | 'status';
  children?: React.ReactNode;
}

const VARIANT_CLASSES: Record<StatusBannerVariant, string> = {
  error: 'border-red-400',
  warning: 'border-accent',
  info: 'border-line',
  success: 'border-green-400',
};

export function StatusBanner({
  variant = 'info',
  title,
  icon,
  actions,
  role,
  className,
  children,
  ...props
}: StatusBannerProps) {
  const resolvedRole = role ?? (variant === 'error' ? 'alert' : 'status');

  return (
    <div
      role={resolvedRole}
      aria-live={resolvedRole === 'alert' ? 'assertive' : 'polite'}
      className={clsx(
        'flex flex-wrap items-center justify-between gap-3 rounded-xl border-2 bg-raised px-4 py-3 text-base text-ink',
        VARIANT_CLASSES[variant],
        className
      )}
      {...props}
    >
      <div className="flex items-start gap-3 min-w-0">
        {icon ? (
          <div className="mt-0.5 flex-shrink-0" aria-hidden="true">
            {icon}
          </div>
        ) : null}
        <div className="min-w-0">
          {title ? <div className="font-display text-lg font-bold">{title}</div> : null}
          {children ? <div>{children}</div> : null}
        </div>
      </div>
      {actions ? <div className="flex items-center gap-2">{actions}</div> : null}
    </div>
  );
}
