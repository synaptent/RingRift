import React from 'react';
import clsx from 'clsx';

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'outline' | 'danger';

export type ButtonSize = 'sm' | 'md' | 'lg';

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  fullWidth?: boolean;
}

const baseClasses =
  'inline-flex items-center justify-center gap-2 rounded-xl font-display font-bold transition-[transform,box-shadow,background-color] duration-100 disabled:opacity-55 disabled:cursor-not-allowed';

const variantClasses: Record<ButtonVariant, string> = {
  primary:
    'bg-accent text-on-accent shadow-[0_4px_0_var(--color-accent-edge)] hover:bg-accent-hover active:translate-y-[3px] active:shadow-[0_1px_0_var(--color-accent-edge)]',
  secondary: 'bg-slate-700 text-slate-100 hover:bg-slate-600 active:translate-y-px',
  ghost: 'bg-transparent text-slate-200 hover:bg-slate-800/60',
  outline:
    'border-2 border-slate-300 bg-transparent text-slate-100 hover:bg-slate-800/60 active:translate-y-px',
  danger: 'bg-red-600 text-white hover:bg-red-700 active:translate-y-px',
};

const sizeClasses: Record<ButtonSize, string> = {
  sm: 'min-h-[36px] px-3 py-1.5 text-sm',
  md: 'min-h-[44px] px-4 py-2 text-base',
  lg: 'min-h-[52px] px-6 py-2.5 text-lg',
};

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ variant = 'primary', size = 'md', fullWidth, className, type = 'button', ...props }, ref) => {
    return (
      <button
        ref={ref}
        type={type}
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

Button.displayName = 'Button';
