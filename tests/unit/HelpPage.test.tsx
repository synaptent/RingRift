import '@testing-library/jest-dom';
import { fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { WelcomeBanner } from '../../src/client/components/WelcomeBanner';
import { getTeachingContent, TEACHING_TOPICS } from '../../src/client/components/TeachingOverlay';
import HelpPage from '../../src/client/pages/HelpPage';

// The site navigation on this page asks who is signed in.
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null, logout: jest.fn() }),
}));

function openHelp(path = '/help') {
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/" element={<WelcomeBanner />} />
        <Route path="/help" element={<HelpPage />} />
        <Route path="/help/:topic" element={<HelpPage />} />
      </Routes>
    </MemoryRouter>
  );
}

const search = (value: string) =>
  fireEvent.change(screen.getByRole('textbox'), { target: { value } });
const topicLinks = () =>
  screen.getAllByRole('link').filter((link) => link.getAttribute('href')?.startsWith('/help/'));

describe('Help and rules navigation', () => {
  it('opens the topic list from Read the Rules on the welcome banner', async () => {
    const user = userEvent.setup();
    openHelp('/');
    await user.click(screen.getByRole('link', { name: /Read the Rules/i }));
    expect(screen.queryByText('Unknown help topic')).not.toBeInTheDocument();
    expect(topicLinks()).toHaveLength(TEACHING_TOPICS.length);
  });

  it.each([
    ['last player standing', 'victory_stalemate'],
    ['legal moves', 'active_no_moves'],
    ['lines', 'line_bonus'],
    ['capture ', 'chain_capture'],
    ['  CHaiN    CapTure  ', 'chain_capture'],
    ['line_bonus', 'line_bonus'],
    ['Line Bonus', 'line_bonus'],
    ['victory stalemate', 'victory_stalemate'],
  ])('finds the right lesson from "%s"', (query, topic) => {
    openHelp();
    search(query);
    expect(topicLinks().map((link) => link.getAttribute('href'))).toContain('/help/' + topic);
  });

  it.each([
    'buried rings',
    'stack strike',
    'stack-strike',
    'temporarily eliminated',
    '  TEMPORARILY   Eliminated ',
  ])('finds the recovery lesson from the explanation "%s"', (query) => {
    openHelp();
    search(query);
    expect(topicLinks().map((link) => link.getAttribute('href'))).toContain(
      '/help/recovery_action'
    );
  });

  it.each([
    ['recovery action', 'recovery_action'],
    ['chain capture', 'chain_capture'],
  ])('prioritizes lesson names over mentions in tips for "%s"', (query, topic) => {
    openHelp();
    search(query);
    expect(topicLinks().map((link) => link.getAttribute('href'))).toEqual(['/help/' + topic]);
  });

  it('does not treat punctuation as a request for all lessons', () => {
    openHelp();
    search('???');
    expect(topicLinks()).toHaveLength(0);
    expect(screen.getByText(/No topics match/)).toBeInTheDocument();
  });

  it('lets a player find recovery advice by their buried rings and return to the results', async () => {
    const user = userEvent.setup();
    openHelp();
    await user.type(screen.getByRole('textbox'), 'buried rings');
    await user.click(screen.getByRole('link', { name: /Coming back with a marker/ }));
    const lesson = within(screen.getByRole('dialog'));
    expect(lesson.getByRole('heading', { name: 'Coming back with a marker' })).toBeVisible();
    expect(lesson.getByText(/one of your rings is buried inside a stack/)).toBeVisible();
    expect(lesson.getByText(/Sliding onto a stack/)).toBeVisible();
    await user.click(lesson.getByRole('button', { name: 'Close' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByRole('textbox')).toHaveValue('buried rings');
    expect(screen.getByRole('link', { name: /Coming back with a marker/ })).toBeVisible();
  });

  it('labels each topic link with the lesson title', () => {
    openHelp();
    const links = topicLinks();
    for (const topic of TEACHING_TOPICS) {
      const link = links.find((link) => link.getAttribute('href') === '/help/' + topic);
      expect(link).toHaveTextContent(getTeachingContent(topic).title);
    }
  });

  it('shows an empty result and restores all topics for whitespace', () => {
    openHelp();
    search('missing lesson');
    expect(screen.getByText(/No topics match/)).toBeInTheDocument();
    search('   ');
    expect(topicLinks()).toHaveLength(TEACHING_TOPICS.length);
  });

  it.each(TEACHING_TOPICS)('opens the lesson for %s directly', (topic) => {
    openHelp('/help/' + topic);
    expect(
      within(screen.getByRole('dialog')).getByRole('heading', {
        name: getTeachingContent(topic).title,
      })
    ).toBeInTheDocument();
  });

  it('recovers from an unknown link', async () => {
    const user = userEvent.setup();
    openHelp('/help/unknown-topic');
    expect(screen.getByText('Unknown help topic')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'View topics' }));
    expect(screen.queryByText('Unknown help topic')).not.toBeInTheDocument();
    expect(topicLinks()).toHaveLength(TEACHING_TOPICS.length);
  });

  it('can open and close a topic from the keyboard', async () => {
    const user = userEvent.setup();
    openHelp();
    const link = screen.getByRole('link', { name: /Jumping again/ });
    link.focus();
    expect(link).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(screen.getByRole('dialog')).toHaveTextContent('Jumping again');
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeInTheDocument();
  });
});
