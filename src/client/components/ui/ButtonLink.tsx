import React from 'react';
import clsx from 'clsx';
import { Link, type LinkProps } from 'react-router-dom';

export type ButtonLinkVariant = 'primary' | 'secondary' | 'ghost' | 'outline' | 'danger';
export type ButtonLinkSize = 'sm' | 'md' | 'lg';

export interface ButtonLinkProps extends Omit<LinkProps, 'className'> {
  variant?: ButtonLinkVariant;
  size?: ButtonLinkSize;
  fullWidth?: boolean;
  className?: string;
}

const baseClasses =
  'inline-flex items-center justify-center gap-2 rounded-xl font-display font-bold transition-[transform,box-shadow,background-color] duration-100';

const variantClasses: Record<ButtonLinkVariant, string> = {
  primary:
    'bg-accent text-on-accent shadow-[0_4px_0_var(--color-accent-edge)] hover:bg-accent-hover active:translate-y-[3px] active:shadow-[0_1px_0_var(--color-accent-edge)]',
  secondary: 'bg-slate-700 text-slate-100 hover:bg-slate-600 active:translate-y-px',
  ghost: 'bg-transparent text-slate-200 hover:bg-slate-800/60',
  outline:
    'border-2 border-slate-300 bg-transparent text-slate-100 hover:bg-slate-800/60 active:translate-y-px',
  danger: 'bg-red-600 text-white hover:bg-red-700 active:translate-y-px',
};

const sizeClasses: Record<ButtonLinkSize, string> = {
  sm: 'min-h-[36px] px-3 py-1.5 text-sm',
  md: 'min-h-[44px] px-4 py-2 text-base',
  lg: 'min-h-[52px] px-6 py-2.5 text-lg',
};

export const ButtonLink = React.forwardRef<HTMLAnchorElement, ButtonLinkProps>(
  ({ variant = 'primary', size = 'md', fullWidth, className, ...props }, ref) => {
    return (
      <Link
        ref={ref}
        className={clsx(
          baseClasses,
          variantClasses[variant],
          sizeClasses[size],
          fullWidth && 'w-full',
          className
        )}
        {...props}
      />
    );
  }
);

ButtonLink.displayName = 'ButtonLink';
