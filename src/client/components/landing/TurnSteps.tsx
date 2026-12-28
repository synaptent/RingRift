import { useId } from 'react';
import { useLook } from '../../contexts/ThemeContext';
import { MarkerArt, SquareSpaceArt, StackArt } from '../board/pieces';

type Step = 'place' | 'move' | 'claim';

/** Four spaces in a row, the same four in every step. */
function StepArt({ step }: { step: Step }) {
  const lattice = useLook() === 'lattice';
  const arrow = useId().replace(/[^\w-]/g, '');
  return (
    <svg viewBox="-62 -80 424 142" className="w-full max-w-sm" aria-hidden="true">
      {lattice ? (
        <path d="M0 0H300" stroke="var(--color-ink)" strokeWidth={2} opacity={0.3} />
      ) : (
        <rect x={-60} y={-60} width={420} height={120} rx={8} fill="var(--color-wood)" />
      )}
      {[0, 1, 2, 3].map((x) => (
        <SquareSpaceArt
          key={x}
          x={x * 100}
          y={0}
          dark={x % 2 === 1}
          owner={step === 'claim' ? 1 : undefined}
        />
      ))}
      {step === 'place' && <StackArt x={0} y={0} rings={[1, 1]} />}
      {step === 'move' && (
        <>
          <defs>
            <marker
              id={arrow}
              markerWidth={24}
              markerHeight={24}
              refX={12}
              refY={12}
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M3 3L21 12L3 21z" fill="var(--color-ink)" />
            </marker>
          </defs>
          <MarkerArt x={0} y={0} player={1} />
          <StackArt x={100} y={0} rings={[2]} showHeight={false} />
          <StackArt x={300} y={0} rings={[1, 1, 2]} />
          <path
            d="M10 -56C70 -74 190 -74 246 -58"
            fill="none"
            stroke="var(--color-ink)"
            strokeWidth={5}
            strokeDasharray="1 13"
            strokeLinecap="round"
            markerEnd={`url(#${arrow})`}
          />
        </>
      )}
    </svg>
  );
}

const STEPS: ReadonlyArray<{ step: Step; title: string; body: string }> = [
  {
    step: 'place',
    title: 'Place',
    body: 'Put one to three rings on an empty space, or add one to any stack.',
  },
  {
    step: 'move',
    title: 'Move',
    body: 'Slide that stack in a straight line, at least as far as it is tall. Jump a stack to take its top ring.',
  },
  {
    step: 'claim',
    title: 'Claim',
    body: 'Line up enough of your markers, or seal off an area, and it can become your ground. It usually costs you rings.',
  },
];

/** The three parts of a turn, in the order they happen. */
export function TurnSteps() {
  return (
    <ol className="grid gap-9 md:grid-cols-3">
      {STEPS.map(({ step, title, body }) => (
        <li key={step}>
          <StepArt step={step} />
          <h3 className="mt-3 mb-1 text-2xl font-bold">{title}</h3>
          <p className="max-w-[34ch] text-soft">{body}</p>
        </li>
      ))}
    </ol>
  );
}
