/**
 * A global `[aria-live] { clip: rect(0 0 0 0); width: 1px; ... }` rule in
 * accessibility.css hid every visible live region: all status banners
 * (including "Weaker AI opponent"), the choice countdown, HUD notices and the
 * AI thinking indicator. Screen-reader-only regions hide themselves with
 * .sr-only or inline styles instead, so no global rule may target them.
 */
import fs from 'fs';
import path from 'path';

describe('accessibility.css live regions', () => {
  it('does not hide every [aria-live] element', () => {
    const css = fs.readFileSync(
      path.join(__dirname, '../../../src/client/styles/accessibility.css'),
      'utf8'
    );
    const withoutComments = css.replace(/\/\*[\s\S]*?\*\//g, '');
    expect(withoutComments).not.toMatch(/(^|[\s,}])\[aria-live\]\s*\{/);
  });
});
