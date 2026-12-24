import { SiteNav } from '../components/SiteNav';
import { HeroBoardIllustration } from '../components/landing/HeroBoardIllustration';
import { TurnSteps } from '../components/landing/TurnSteps';
import { ButtonLink } from '../components/ui/ButtonLink';
import { useDocumentTitle } from '../hooks/useDocumentTitle';

const WAYS_TO_WIN = [
  { n: 18, text: 'rings knocked out of the game' },
  { n: 31, text: 'of the 61 spaces are your ground' },
  { n: 3, text: 'rounds as the only player who can still move' },
];

export default function LandingPage() {
  useDocumentTitle();
  return (
    <div className="min-h-screen bg-ground text-ink">
      <SiteNav />
      <main id="main-content">
        <section className="grid items-center overflow-hidden md:min-h-[640px] md:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] md:gap-6 md:pl-[max(1rem,4vw)]">
          <div className="z-10 grid gap-4 px-4 pt-4 md:gap-6 md:px-0 md:py-8">
            <h1 className="text-[clamp(2.4rem,4.8vw,4.25rem)] leading-none font-extrabold">
              A board game about what you leave behind
            </h1>
            <p className="max-w-[34ch] text-lg text-soft sm:max-w-[42ch] md:text-[1.2rem]">
              Stack your rings and jump your rival’s. Every move drops a marker. Join the markers up
              and that ground is yours for good.
            </p>
            <div className="flex flex-wrap gap-3">
              <ButtonLink to="/sandbox" size="lg" className="grow sm:grow-0">
                Play the computer
              </ButtonLink>
              <ButtonLink to="/friend" size="lg" variant="outline" className="grow sm:grow-0">
                Play a friend
              </ButtonLink>
            </div>
            <p className="text-soft">Free. You don’t need an account to play the computer.</p>
          </div>
          <div>
            <HeroBoardIllustration className="mt-4 -mb-8 -ml-[8%] w-[116%] max-w-none -rotate-[7deg] md:my-0 md:ml-[2%] md:w-[118%]" />
          </div>
        </section>

        <section className="bg-deep px-[max(1rem,4vw)] py-16">
          <h2 className="mb-7 text-[clamp(1.75rem,3vw,2.6rem)] leading-tight font-bold">
            How a turn goes
          </h2>
          <TurnSteps />
        </section>

        <section className="bg-wood px-[max(1rem,4vw)] py-16 text-on-wood">
          <h2 className="mb-7 text-[clamp(1.75rem,3vw,2.6rem)] leading-tight font-bold">
            Three ways to win
          </h2>
          <ul className="mb-6 grid gap-9 md:grid-cols-3">
            {WAYS_TO_WIN.map(({ n, text }) => (
              <li key={n}>
                <b className="block font-display text-[5.75rem] leading-none font-extrabold">{n}</b>
                <span className="block max-w-[16em] text-[1.2rem]">{text}</span>
              </li>
            ))}
          </ul>
          <p>Numbers for two players on the small hex board.</p>
        </section>

        <section className="flex flex-wrap items-center gap-x-8 gap-y-4 px-[max(1rem,4vw)] py-14">
          <h2 className="text-[clamp(1.5rem,2.4vw,2rem)] font-bold">
            The first game explains itself
          </h2>
          <ButtonLink to="/sandbox?preset=learn-basics">Start the guided game</ButtonLink>
        </section>
      </main>
    </div>
  );
}
