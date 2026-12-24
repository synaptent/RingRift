import { parseGameNotation, NotationParseError } from '../../src/shared/engine/gameNotation';

describe('RGN recovery_slide tuple extractionStacks & eliminationCount validation (EXT24-RR-09)', () => {
  it('parses recovery_slide with tuple extractionStacks on square8 and hex8', () => {
    const sqText = [
      '[Format "RGN/1"]',
      '[Board "square8"]',
      '[Players "2"]',
      '[Result "*"]',
      '',
      '1. P1:RV (1,2)-(2,2)[opt2][mode=line]@((3,4),(5,6)){(1,2),(2,2),(3,2)}',
      '*',
    ].join('\n');
    const parsedSq = parseGameNotation(sqText);
    expect(parsedSq.moves).toHaveLength(1);
    expect(parsedSq.moves[0].extractionStacks).toEqual(['3,4', '5,6']);
    expect(parsedSq.moves[0].collapsedMarkers).toEqual([
      { x: 1, y: 2 },
      { x: 2, y: 2 },
      { x: 3, y: 2 },
    ]);

    const hexText = [
      '[Format "RGN/1"]',
      '[Board "hex8"]',
      '[Players "2"]',
      '[Result "*"]',
      '',
      '1. P1:RV (0,0,0)-(1,-1,0)[opt1][mode=fallback]@((1,0,-1),(0,1,-1))',
      '*',
    ].join('\n');
    const parsedHex = parseGameNotation(hexText);
    expect(parsedHex.moves).toHaveLength(1);
    expect(parsedHex.moves[0].extractionStacks).toEqual(['1,0,-1', '0,1,-1']);
  });

  it('rejects zero elimination count x0 on eliminate_rings_from_stack', () => {
    const text = [
      '[Format "RGN/1"]',
      '[Board "square8"]',
      '[Players "2"]',
      '[Result "*"]',
      '',
      '1. P1:EL a1x0[line]',
      '*',
    ].join('\n');
    expect(() => parseGameNotation(text)).toThrow(NotationParseError);
  });

  it.each(['a'.repeat(32), '(3,4),'.repeat(2000), '('.repeat(2000)])(
    'refuses an unclosed stack list quickly',
    (list) => {
      const text = [
        '[Format "RGN/1"]',
        '[Board "square8"]',
        '[Players "2"]',
        '[Result "*"]',
        '',
        `1. P1:RV a1-b2@(${list}`,
        '*',
      ].join('\n');
      const start = Date.now();
      expect(() => parseGameNotation(text)).toThrow(NotationParseError);
      expect(Date.now() - start).toBeLessThan(2000);
    }
  );
});
