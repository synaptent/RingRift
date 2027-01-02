import { BackgroundPicker, LookPicker, StackPicker } from '../components/LookPicker';
import { SiteNav } from '../components/SiteNav';
import { HeroBoardIllustration } from '../components/landing/HeroBoardIllustration';
import { TurnSteps } from '../components/landing/TurnSteps';
import { ButtonLink } from '../components/ui/ButtonLink';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { computeTerritoryVictoryMinimum } from '../../shared/engine/core';
import { rulesForNewGame } from '../../shared/engine/standardRules';

const SKILLED = rulesForNewGame('square8', 2, { level: 'skilled' });

const WAYS_TO_WIN = [
  {
    n: SKILLED.pointsTarget,
    text: 'points: the rings you knock out in a turn, times your stacks when it ends',
  },
  {
    n: computeTerritoryVictoryMinimum(64, 2, SKILLED),
    text: 'of the 64 spaces are your ground, and your rival has less',
  },
  { n: 3, text: 'rounds as the only player who can still move' },
];

const BAND = 'px-[max(1rem,4vw)]';
const BAND_TITLE = 'text-[clamp(1.75rem,3vw,2.6rem)] leading-tight font-bold';

export default function LandingPage() {
  useDocumentTitle();
  return (
    <div className="min-h-screen bg-ground text-ink">
      <SiteNav />
      <main id="main-content">
        <section
          className={`${BAND} grid items-center gap-x-12 gap-y-8 pt-2 pb-8 md:grid-cols-[minmax(0,1fr)_minmax(0,min(33.5rem,46vw))]`}
        >
          <div className="grid gap-4 md:gap-6">
            <h1 className="text-[clamp(2.4rem,4.8vw,4.5rem)] leading-none font-extrabold">
              A board game about what you leave behind
            </h1>
            <p className="max-w-[42ch] text-lg text-soft md:text-[1.2rem]">
              Stack your rings and jump your rival’s. Every move leaves something behind. Join your
              markers up and that ground is yours for good.
            </p>
            <div className="grid justify-items-start gap-3">
              <ButtonLink to="/sandbox?preset=learn-basics" size="lg" className="w-full sm:w-auto">
                Start the guided game
              </ButtonLink>
              <p className="text-soft">Play an easy computer with hints. No account needed.</p>
            </div>
            <div className="flex flex-wrap gap-3">
              <ButtonLink to="/sandbox" variant="outline" className="grow sm:grow-0">
                Play the computer
              </ButtonLink>
              <ButtonLink to="/friend" variant="outline" className="grow sm:grow-0">
                Play a friend
              </ButtonLink>
            </div>
          </div>
          <HeroBoardIllustration className="mx-auto w-full max-w-xl" />
        </section>

        <section className={`${BAND} grid gap-4 pb-14 lg:gap-6`}>
          <LookPicker
            legend="Choose how your board looks"
            legendClassName="mb-3 font-display text-xl font-bold"
            className="grid-cols-2 sm:grid-cols-4 xl:grid-cols-7"
          />
          <div className="grid gap-4 sm:grid-cols-2 lg:max-w-3xl lg:gap-8">
            <StackPicker legendClassName="mb-3 font-display text-xl font-bold" />
            <BackgroundPicker legendClassName="mb-3 font-display text-xl font-bold" />
          </div>
        </section>

        <section className={`${BAND} bg-deep py-16`}>
          <h2 className={`${BAND_TITLE} mb-7`}>How a turn goes</h2>
          <TurnSteps />
        </section>

        <section className={`${BAND} meadow bg-wood py-16 text-on-wood`}>
          <h2 className={`${BAND_TITLE} mb-7`}>Three ways to win</h2>
          <ul className="mb-6 grid gap-9 md:grid-cols-3">
            {WAYS_TO_WIN.map(({ n, text }) => (
              <li key={text}>
                <b className="block font-display text-[5.75rem] leading-none font-extrabold">{n}</b>
                <span className="block max-w-[16em] text-[1.2rem]">{text}</span>
              </li>
            ))}
          </ul>
          <p>
            Numbers for two players on the small square board with the Skilled rules. The small hex
            board needs {rulesForNewGame('hex8', 2, { level: 'skilled' }).pointsTarget} points or 31
            of its 61 spaces. The guided game has the Simple rules, and{' '}
            {rulesForNewGame('square8', 2, { level: 'simple' }).pointsTarget} points win it.
          </p>
        </section>

        <section className={`${BAND} flex flex-wrap items-center gap-x-8 gap-y-4 py-14`}>
          <h2 className="text-[clamp(1.5rem,2.4vw,2rem)] font-bold">
            The first game explains itself
          </h2>
          <ButtonLink to="/sandbox?preset=learn-basics">Play with hints</ButtonLink>
        </section>
      </main>
    </div>
  );
}
