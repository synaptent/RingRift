export interface WaysToWinProps {
  /** Rings a player must knock out in this game. */
  ringGoal?: number | undefined;
  /** Spaces a player must hold in this game. */
  territoryGoal?: number | undefined;
  /** The land target of RR-CANON-R064: the goal is enough, whatever the others hold. */
  territoryAlone?: boolean | undefined;
  /** Set when points win; in classic games rings out win. */
  pointsGoal?: number | undefined;
  /** Rounds are counted by the real moves that players made (RR-CANON-R174). */
  realMovesOnly?: boolean | undefined;
}

export const ringsOutWin = (ringGoal?: number) => ({
  name: 'Rings out',
  text: `Get ${ringGoal ? `${ringGoal} rings` : 'enough rings'} off the board. Every ring you remove counts, including rings you give up.`,
});

/** The three ways to win, with this game's numbers. */
export function WaysToWin({
  ringGoal,
  territoryGoal,
  territoryAlone,
  pointsGoal,
  realMovesOnly,
}: WaysToWinProps) {
  const ways = [
    pointsGoal
      ? {
          name: 'Points',
          text: `Score ${pointsGoal} points. A turn scores the rings you took out times the stacks you control when it ends.`,
        }
      : ringsOutWin(ringGoal),
    {
      name: 'Territory',
      text: `Hold ${territoryGoal ? `${territoryGoal} spaces` : 'more than your share of the board'}${territoryAlone ? '' : ', and more than everyone else together'}.`,
    },
    {
      name: 'Last one moving',
      text: realMovesOnly
        ? 'Be the only player who makes real moves for 3 rounds in a row. Placing one ring and losing it on a marker is not one.'
        : 'Be the only player able to place, move or jump for 3 rounds in a row.',
    },
  ];
  return (
    <dl className="grid gap-2 text-base" data-testid="victory-conditions-help">
      {ways.map(({ name, text }) => (
        <div key={name}>
          <dt className="font-bold">{name}</dt>
          <dd className="text-soft">{text}</dd>
        </div>
      ))}
    </dl>
  );
}
