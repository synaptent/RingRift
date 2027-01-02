import { useState, useMemo } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  TeachingOverlay,
  getTeachingContent,
  parseTeachingTopic,
  TEACHING_TOPICS,
} from '../components/TeachingOverlay';
import { StatusBanner } from '../components/ui/StatusBanner';
import { Button } from '../components/ui/Button';
import { ButtonLink } from '../components/ui/ButtonLink';
import { rulesForNewGame } from '../../shared/engine/standardRules';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { Input } from '../components/ui/Input';
import { SiteNav } from '../components/SiteNav';
import { TurnSteps } from '../components/landing/TurnSteps';

function searchText(text: string) {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();
}

export default function HelpPage() {
  useDocumentTitle(
    'Help',
    'Learn how to play RingRift. Rules, strategies, and tips for all board types.'
  );
  const navigate = useNavigate();
  const { topic } = useParams<{ topic?: string }>();
  const [search, setSearch] = useState('');

  const parsedTopic = parseTeachingTopic(topic);
  const hasInvalidTopicParam = !!topic && !parsedTopic;

  const filteredTopics = useMemo(() => {
    if (!search.trim()) return TEACHING_TOPICS;
    const query = searchText(search);
    if (!query) return [];

    // A lesson name or shared link ID is more specific than a mention in another lesson.
    const named = TEACHING_TOPICS.filter(
      (topic) =>
        searchText(topic).includes(query) ||
        searchText(getTeachingContent(topic).title).includes(query) ||
        searchText(getTeachingContent(topic).alsoKnownAs ?? '').includes(query)
    );
    if (named.length) return named;

    return TEACHING_TOPICS.filter((topic) => {
      const { description, tips } = getTeachingContent(topic);
      return [description, ...tips].some((text) => searchText(text).includes(query));
    });
  }, [search]);

  return (
    <div className="min-h-screen bg-ground text-ink">
      <SiteNav />
      <main id="main-content" className="mx-auto max-w-6xl space-y-14 px-4 pt-6 pb-16 sm:px-6">
        <section className="space-y-8">
          <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
            <h1 className="text-4xl leading-none font-extrabold sm:text-5xl">How to play</h1>
            <ButtonLink to="/sandbox?preset=learn-basics">Start the guided game</ButtonLink>
          </div>
          <p className="max-w-[60ch] text-lg text-soft">
            You win by scoring enough points for the rings you knock out, by owning enough of the
            board, or by being the last player who can still move.
          </p>
          <p className="max-w-[60ch] text-soft">
            Two players start with 24 rings each on the small boards. On the small square board{' '}
            {rulesForNewGame('square8', 2).pointsTarget} points win, on the small hex board{' '}
            {rulesForNewGame('hex8', 2).pointsTarget}. With three or four players you need less of
            the board, and on the small hex board everyone starts with{' '}
            {rulesForNewGame('hex8', 3).ringsPerPlayer} rings.
          </p>
          <p className="max-w-[60ch] text-soft">
            With two players on the small boards, a stack may leave one of its rings behind instead
            of a marker. The starter rules leave that out, and the guided game uses them. Then{' '}
            {rulesForNewGame('square8', 2, { leaveRing: false }).pointsTarget} points win on the
            small square board and {rulesForNewGame('hex8', 2, { leaveRing: false }).pointsTarget}{' '}
            on the small hex board.
          </p>
          <p className="max-w-[60ch] text-soft">
            On this device you can also try a 10x10 board. It is still being tested. Everyone starts
            with {rulesForNewGame('square10', 2).ringsPerPlayer} rings, and{' '}
            {rulesForNewGame('square10', 2).pointsTarget} points win with two players,{' '}
            {rulesForNewGame('square10', 3).pointsTarget} with three and{' '}
            {rulesForNewGame('square10', 4).pointsTarget} with four.
          </p>
          <TurnSteps />
        </section>

        <section className="space-y-5">
          <h2 className="text-3xl font-bold">Every rule, one at a time</h2>
          <Input
            type="text"
            aria-label="Search topics"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search the rules"
            className="max-w-md"
          />

          {hasInvalidTopicParam ? (
            <StatusBanner
              variant="error"
              title="Unknown help topic"
              actions={
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => navigate('/help')}
                >
                  View topics
                </Button>
              }
            >
              There is no topic called “{topic}”.
            </StatusBanner>
          ) : null}

          {filteredTopics.length === 0 ? (
            <p className="py-8 text-soft">No topics match “{search}”</p>
          ) : (
            <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {filteredTopics.map((t) => {
                const { title, description } = getTeachingContent(t);
                return (
                  <li key={t}>
                    <Link
                      to={`/help/${t}`}
                      className="block h-full rounded-2xl border-3 border-transparent bg-raised px-5 py-4 hover:border-line"
                    >
                      <span className="block font-display text-lg font-bold">{title}</span>
                      <span className="mt-1 block text-soft">{description}</span>
                    </Link>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        <TeachingOverlay
          topic={parsedTopic ?? 'ring_placement'}
          isOpen={parsedTopic !== null}
          onClose={() => navigate('/help', { replace: true })}
          position="center"
        />
      </main>
    </div>
  );
}
