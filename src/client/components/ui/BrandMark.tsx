import React from 'react';

/**
 * The RingRift logo: two rings split by the rift. Drawn in the current text
 * colour, so it sits on any background. Give it a title only where no nearby
 * text already says "RingRift".
 */
export const BrandMark: React.FC<{ className?: string; title?: string }> = ({
  className = 'h-8 w-8',
  title,
}) => (
  <svg
    viewBox="7 8 226 226"
    className={className}
    {...(title ? { role: 'img', 'aria-label': title } : { 'aria-hidden': true })}
  >
    <g fill="none" stroke="currentColor">
      <circle cx="120" cy="121" r="105" strokeWidth="16" />
      <path d="M110 44.7A77 77 0 0 0 91.5 192.5M142 47.2A77 77 0 0 1 112 197.6" strokeWidth="11" />
    </g>
    <path
      fill="currentColor"
      d="M125.5 18L104 105.5L118 137L93 222L107 222L133 137L118.5 104L138.5 18z"
    />
  </svg>
);
