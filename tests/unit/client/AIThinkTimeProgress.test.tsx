import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { AIThinkTimeProgress } from '../../../src/client/components/AIThinkTimeProgress';

describe('AIThinkTimeProgress', () => {
  it('shows a typical time for a strong level early in its search', () => {
    render(
      <AIThinkTimeProgress isAiThinking thinkingStartedAt={Date.now() - 1_000} aiDifficulty={10} />
    );
    expect(screen.getByText('Typical wait per decision ~25s')).toBeInTheDocument();
  });

  it('explains a long search instead of looking stuck', () => {
    render(
      <AIThinkTimeProgress isAiThinking thinkingStartedAt={Date.now() - 30_000} aiDifficulty={10} />
    );
    expect(
      screen.getByText('Still searching. Level 10 can take up to ~90s per decision.')
    ).toBeInTheDocument();
  });
});
