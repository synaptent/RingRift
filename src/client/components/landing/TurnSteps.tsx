import { HexSpaceArt, MarkerArt, StackArt } from '../board/pieces';

type Step = 'place' | 'move' | 'claim';

function StepArt({ step }: { step: Step }) {
  return (
    <svg viewBox="-70 -75 325 140" className="h-28 w-auto sm:h-32" aria-hidden="true">
      {[-10, 90, 190].map((x) => (
        <HexSpaceArt key={x} x={x} y={0} owner={step === 'claim' ? 1 : undefined} />
      ))}
      {step === 'place' && <StackArt x={90} y={0} rings={[1, 1, 1]} />}
      {step === 'move' && (
        <>
          <MarkerArt x={-10} y={0} player={1} />
          <StackArt x={90} y={0} rings={[2]} />
          <StackArt x={190} y={0} rings={[1, 1]} />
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
    body: 'Enough of your markers in a row (four with two players) turn into your ground, usually for the price of a ring. You can also claim an area you seal off, for the top of one of your stacks.',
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
