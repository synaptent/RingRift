import React from 'react';
import clsx from 'clsx';

export type InputSize = 'sm' | 'md' | 'lg';

export interface InputProps extends Omit<React.InputHTMLAttributes<HTMLInputElement>, 'size'> {
  size?: InputSize;
  invalid?: boolean;
}

const baseClasses =
  'w-full rounded-lg border-2 bg-slate-900 px-3 text-ink placeholder:text-slate-500 transition-colors duration-200 focus:outline-none focus:ring-2 focus:ring-emerald-500';

const sizeClasses: Record<InputSize, string> = {
  sm: 'min-h-[36px] text-sm py-1.5',
  md: 'min-h-[44px] text-base py-2',
  lg: 'min-h-[52px] text-lg py-2.5',
};

export const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ size = 'md', invalid, className, ...props }, ref) => {
    return (
      <input
        ref={ref}
        className={clsx(
          baseClasses,
          sizeClasses[size],
          invalid ? 'border-red-600 focus:ring-red-500' : 'border-slate-600',
          className
        )}
        {...props}
      />
    );
  }
);

Input.displayName = 'Input';
