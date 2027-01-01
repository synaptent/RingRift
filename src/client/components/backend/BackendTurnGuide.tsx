import { SwapOffer } from '../SwapOffer';
import { useLayoutEffect, useRef, useState } from 'react';
import { isMoveValidInPhase } from '../../../shared/engine/phaseValidation';
import { didCurrentTurnIncludeRecoverySlide } from '../../../shared/engine/turnHistory';
import {
  positionToString,
  type GameState,
  type Move,
  type PlayerChoice,
  type Position,
  type RingEliminationChoice,
} from '../../../shared/types/game';
import type { DecisionAutoResolvedMeta } from '../../../shared/types/websocket';
import type { HUDViewModel } from '../../adapters/gameViewModels';
import type { NO_ACTION_MOVE_TYPES } from '../../hooks/useAutoAdvancePhases';
import type { PendingRingPlacement } from '../../hooks/useBackendBoardHandlers';
import type { RingToLeave } from '../../hooks/useRingToLeave';
import { preventRepeatedChoice, useChoiceRevision } from '../../hooks/useChoiceRevision';
import { useTurnHelp, type RulesUxHelpContext } from '../../hooks/useTurnHelp';
import { revealBesideBoard } from '../../hooks/useLineRewardVisibility';
import { AIThinkTimeProgress } from '../AIThinkTimeProgress';
import { TeachingOverlay } from '../TeachingOverlay';
import { lineCostsRing } from '../../utils/lineRewardDisplay';
import { describeChoiceTimeout } from '../../utils/choiceTimeout';
import { LineRewardChoices } from '../game/LineRewardChoices';
import {
  DECLINE_LABEL,
  areasOnOffer,
  describeJumps,
  describeClaimCost,
  describeLandings,
  describeLastTurn,
  describeLeaving,
  getTurnGuide,
  whyClaimable,
  type OptionalStep,
  type TurnGuide,
} from '../game/turnGuide';
import { Button } from '../ui/Button';
import { TimedTurnGuide } from './BackendDecisionClock';

type LineRewardOption = Extract<PlayerChoice, { type: 'line_reward_option' }>['options'][number];

export interface BackendTurnGuideProps {
  gameState: GameState;
  /** Players already carry the names to show on this screen. */
  viewModel: HUDViewModel;
  helpContext: RulesUxHelpContext;
  /** Undefined for someone who only watches. */
  mySeat: number | undefined;
  isMyTurn: boolean;
  isConnected: boolean;
  /** The player's move has left, and the server has yet to answer. */
  isSendingMove: boolean;
  onReconnect?: (() => void) | undefined;
  onRetryPass?: (() => void) | null;
  movingAutomatically?: boolean;
  /** Set once the game has ended. */
  result: { title: string; text: string; onShow: (() => void) | undefined } | null;
  validMoves: readonly Move[];
  pendingChoice: PlayerChoice | null;
  onChoose: (choice: PlayerChoice, option: PlayerChoice['options'][number]) => void;
  selected: Position | undefined;
  landings: readonly Position[];
  showValidTargets?: boolean;
  placement: PendingRingPlacement | null;
  /** What the chosen stack will leave on its space, when it has a choice. */
  ringToLeave?: RingToLeave | undefined;
  onPlacementCount: (count: number) => void;
  onCancelPlacement: () => void;
  /** Rings have to be given up, and the board already shows which stacks can pay. */
  mustPay: boolean;
  optionalStep: OptionalStep | null;
  onDecline: () => void;
  onSwapColours: (() => void) | undefined;
  controlsOpen?: boolean;
  guardDismiss?: (close: () => void) => (event?: React.MouseEvent) => void;
  /** Why the last press did nothing. */
  warning: string | null;
  /** The server is about to choose for the player. */
  isTimeNearlyUp: boolean;
  autoResolved: DecisionAutoResolvedMeta | null;
  thinkingAI: GameState['players'][number] | null;
}

// Mounted once per AI decision. Ordinary socket updates keep the same timer.
function ComputerProgress({
  player,
  gameState,
}: {
  player: GameState['players'][number];
  gameState: GameState;
}) {
  const [startedAt] = useState(Date.now);
  return (
    <AIThinkTimeProgress
      isAiThinking
      thinkingStartedAt={startedAt}
      aiDifficulty={player.aiProfile?.difficulty ?? player.aiDifficulty ?? 5}
      game={gameState}
    />
  );
}

const PAYMENT_REASON: Partial<
  Record<GameState['currentPhase'], RingEliminationChoice['eliminationContext']>
> = { territory_processing: 'territory', forced_elimination: 'forced' };

// Only forced records. A voluntary skip is still a decision.
const PASS_TITLES: Partial<Record<Move['type'], string>> = {
  no_placement_action: 'No ring can be placed',
  no_movement_action: 'No stack can move',
  no_line_action: 'No line to settle',
  no_territory_action: 'No area to claim',
} satisfies Partial<Record<(typeof NO_ACTION_MOVE_TYPES)[number], string>>;

/** Decisions the player makes in the guide or on the board, not in a dialog. */
export function isAnsweredOnPage(choice: PlayerChoice): boolean {
  return (
    choice.type === 'ring_elimination' ||
    choice.type === 'region_order' ||
    choice.type === 'line_reward_option'
  );
}

/** What to do now in a game that runs on the server. */
export function BackendTurnGuide({
  gameState,
  viewModel,
  helpContext,
  mySeat,
  isMyTurn,
  isConnected,
  isSendingMove,
  onReconnect,
  onRetryPass,
  movingAutomatically,
  result,
  validMoves,
  pendingChoice,
  onChoose,
  selected,
  landings,
  showValidTargets = true,
  placement,
  ringToLeave,
  onPlacementCount,
  onCancelPlacement,
  mustPay,
  optionalStep,
  onDecline,
  onSwapColours,
  controlsOpen,
  guardDismiss = (close) => close,
  warning,
  isTimeNearlyUp,
  autoResolved,
  thinkingAI,
}: BackendTurnGuideProps) {
  const { board, currentPhase: phase, currentPlayer, moveHistory } = gameState;
  // Retire the card on a confirmed step, even between jumps in the same chain.
  // A clock refresh or a rejected move leaves the player reading the same lesson.
  const lessonKey = isMyTurn
    ? [gameState.id, currentPlayer, phase, moveHistory.length].join(':')
    : gameState.id;
  const help = useTurnHelp(viewModel, helpContext, false, lessonKey);
  const nameOf = (player: number) =>
    viewModel.players.find((p) => p.playerNumber === player)?.username ?? `Player ${player}`;
  const isPlaying = mySeat !== undefined;
  const choice = isPlaying ? pendingChoice : null;
  const linePaymentWaived =
    choice?.type === 'line_reward_option' && !lineCostsRing(gameState, choice.playerNumber);
  const revision = useChoiceRevision(choice);
  const canAct = isPlaying && isConnected && !result && (isMyTurn || !!choice);

  // A game can reopen with a jump available and “Don't jump” below the screen.
  // Only reveal it on arrival. A move during play must not shift the next landing.
  const skipOnArrival = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    const skip = skipOnArrival.current;
    if (
      skip &&
      document.scrollingElement?.scrollTop === 0 &&
      document.activeElement === document.body
    ) {
      revealBesideBoard(skip);
    }
  }, []);

  // Even one opponent can push the running clock and ring counts off a phone.
  // The swap offer handles its own scroll. Never move a board during placement.
  const shown = useRef<string | null>(null);
  const opening =
    canAct &&
    !choice &&
    !placement &&
    !selected &&
    phase === 'ring_placement' &&
    !onSwapColours &&
    !isSendingMove &&
    !moveHistory.some((move) => move.player === currentPlayer)
      ? gameState.id
      : null;
  useLayoutEffect(() => {
    if (!opening || shown.current === opening) return;
    shown.current = opening;
    const page = document.scrollingElement;
    const table = document.querySelector('main .game-table');
    const grid = table?.querySelector('[role="grid"]');
    const guide = table?.querySelector('.game-table-guide');
    if (
      !page ||
      page.scrollTop !== 0 ||
      !grid ||
      !guide ||
      document.activeElement !== document.body ||
      document.querySelector('[aria-modal="true"], dialog[open]')
    )
      return;

    const board = grid.getBoundingClientRect();
    const turn = guide.getBoundingClientRect();
    // Leave side-by-side layouts alone and keep every playable row in view.
    // Allow a little room for a returning browser bar before the first tap.
    const below = Math.ceil(turn.bottom) + 16 - window.innerHeight;
    if (turn.top < board.bottom || below <= 0) return;
    page.scrollTop = Math.max(0, Math.min(Math.floor(board.top) - 8, below));
  }, [opening]);

  const retryPass = canAct && !choice && onRetryPass;
  const only = validMoves.length === 1 ? validMoves[0] : undefined;
  const passTitle =
    canAct &&
    !choice &&
    !mustPay &&
    !placement &&
    !optionalStep &&
    !onSwapColours &&
    gameState.gameStatus === 'active' &&
    only?.player === currentPlayer &&
    isMoveValidInPhase(only.type, phase)
      ? PASS_TITLES[only.type]
      : undefined;

  const guide = ((): TurnGuide => {
    if (result) return { title: result.title, text: result.text, topic: null };
    if (!isConnected) {
      return {
        title: isPlaying ? 'Moves are paused' : 'The picture is paused',
        text: onReconnect
          ? 'Check your connection, then rejoin the game.'
          : 'The game carries on when the connection is back.',
        topic: null,
      };
    }
    if (movingAutomatically && canAct && !choice) {
      if (phase === 'chain_capture' || only?.type === 'overtaking_capture') {
        const chain = phase === 'chain_capture';
        return {
          title: 'Only one jump',
          text: retryPass
            ? 'The jump was not confirmed. Try again.'
            : chain
              ? 'The chain continues automatically.'
              : 'Your only move is a jump. It plays automatically.',
          topic: chain ? 'chain_capture' : 'capturing',
        };
      }
      return {
        title: 'Only one legal move',
        text: retryPass
          ? 'The move was not confirmed. Try again.'
          : 'Your stack moves automatically.',
        topic: null,
      };
    }
    if (retryPass) {
      return {
        title: passTitle ?? 'Pass',
        text: 'The pass was not confirmed. Try again to continue.',
        topic: null,
      };
    }
    if (passTitle) {
      return { title: passTitle, text: 'Play continues automatically.', topic: null };
    }
    const isComputer = gameState.players.some(
      (p) => p.playerNumber === currentPlayer && p.type === 'ai'
    );
    if (!isPlaying && !isComputer) {
      return { title: `${nameOf(currentPlayer)} to play`, text: '', topic: null };
    }
    const from = placement?.position ?? selected;
    const height =
      (from ? (board.stacks.get(positionToString(from))?.stackHeight ?? 0) : 0) +
      (placement?.currentCount ?? 0);
    return getTurnGuide({
      phase,
      showValidTargets,
      actor: {
        name: nameOf(currentPlayer),
        kind: canAct ? 'you' : isComputer ? 'computer' : 'remote',
      },
      choice,
      linePaymentWaived,
      canPlace: validMoves.some((move) => move.type === 'place_ring'),
      canMoveNow: phase !== 'ring_placement' || validMoves.some((m) => m.type !== 'place_ring'),
      picked: from && height > 0 ? { height, ...describeLandings(board, from, landings) } : null,
      canAddRing:
        phase === 'ring_placement' &&
        !placement &&
        !!selected &&
        validMoves.some(
          (move) =>
            move.type === 'place_ring' && positionToString(move.to) === positionToString(selected)
        ),
      leaving:
        canAct && ringToLeave && !isSendingMove
          ? describeLeaving(
              ringToLeave,
              currentPlayer,
              nameOf,
              phase === 'ring_placement' &&
                (!!placement ||
                  validMoves.some(
                    (move) =>
                      move.type === 'place_ring' &&
                      positionToString(move.to) === positionToString(ringToLeave.position)
                  ))
            )
          : undefined,
      isSending: isSendingMove,
      mustSlide: validMoves.some((move) => move.type === 'recovery_slide'),
      ...describeJumps(gameState, validMoves, choice),
      ...(mustPay && { owesRingsFor: PAYMENT_REASON[phase] ?? 'line' }),
      optionalStep,
      claimReason: whyClaimable(board, areasOnOffer(choice), nameOf),
      lastStackClaims: describeClaimCost(gameState, areasOnOffer(choice)),
      claimAfterSlide: didCurrentTurnIncludeRecoverySlide(gameState, currentPlayer),
    });
  })();

  const { topic } = guide;
  const showSwap = canAct && onSwapColours;
  // An automatic move needs no landing tap. Keep its progress or retry instruction visible.
  const showHint =
    isPlaying &&
    isConnected &&
    !result &&
    gameState.gameStatus === 'active' &&
    !passTitle &&
    !movingAutomatically;
  return (
    <>
      <TimedTurnGuide
        phase={phase}
        guide={guide}
        swapOffer={
          showSwap && (
            <SwapOffer compact onSwap={showSwap} covered={controlsOpen || !!help.overlay} />
          )
        }
        warning={showHint ? warning : null}
        lastTurn={
          !result && isConnected && !selected && !placement
            ? describeLastTurn(moveHistory, currentPlayer, nameOf)
            : null
        }
        placement={
          canAct && placement
            ? {
                counts: placement.placeMovesAtPos.map((move) => move.placementCount ?? 1),
                current: placement.currentCount,
                onChoose: onPlacementCount,
                ...(!retryPass && { onCancel: onCancelPlacement }),
              }
            : null
        }
        timed={canAct && !!choice && isAnsweredOnPage(choice)}
        timeoutAction={choice ? describeChoiceTimeout(choice, gameState.boardType) : undefined}
        onHelp={topic ? (event) => help.showTopic(topic, event) : undefined}
        actions={
          result?.onShow ? (
            <Button onClick={result.onShow}>See the result</Button>
          ) : !isConnected && !result && onReconnect ? (
            <Button onClick={onReconnect}>Reconnect</Button>
          ) : retryPass ? (
            <Button onClick={retryPass} onKeyDown={preventRepeatedChoice}>
              {movingAutomatically ? 'Retry move' : 'Retry pass'}
            </Button>
          ) : canAct && !placement && optionalStep ? (
            <Button
              variant="outline"
              key={JSON.stringify([
                gameState.id,
                currentPlayer,
                phase,
                moveHistory.length,
                optionalStep,
                revision,
              ])}
              ref={optionalStep === 'capture' ? skipOnArrival : undefined}
              onClick={onDecline}
              onKeyDown={preventRepeatedChoice}
              data-testid={`backend-skip-${optionalStep}-button`}
            >
              {DECLINE_LABEL[optionalStep]}
            </Button>
          ) : null
        }
      >
        {canAct && choice?.type === 'line_reward_option' && (
          <LineRewardChoices
            guardDismiss={guardDismiss}
            waived={linePaymentWaived}
            boardType={gameState.boardType}
            choice={choice}
            // With segments, the id names a move that maps to one of the two rules options.
            onSelect={(id) => onChoose(choice, id as LineRewardOption)}
          />
        )}
        {canAct && !choice && !passTitle && isTimeNearlyUp && (
          <p className="font-medium text-red-300">
            Time is nearly up. If you don't choose, the game chooses for you.
          </p>
        )}
        {!result && isConnected && thinkingAI && (
          <ComputerProgress
            key={[
              gameState.id,
              thinkingAI.playerNumber,
              thinkingAI.id,
              phase,
              moveHistory.length,
              gameState.history?.length,
            ].join(':')}
            player={thinkingAI}
            gameState={gameState}
          />
        )}
        {!result && autoResolved && (
          <p className="text-soft">
            {autoResolved.reason === 'timeout' ? 'Time ran out, so the game' : 'The game'} chose for{' '}
            {autoResolved.actingPlayerNumber === mySeat
              ? 'you'
              : nameOf(autoResolved.actingPlayerNumber)}
            .
          </p>
        )}
        {!result && help.situation && phase !== 'forced_elimination' && (
          <div className="grid justify-items-start gap-1">
            <p>
              <b>{help.situation.title}.</b> {help.situation.body}
            </p>
            {help.situationButton && (
              <Button variant="ghost" {...help.situationButton}>
                Why this happens
              </Button>
            )}
          </div>
        )}
      </TimedTurnGuide>
      {help.overlay && (
        <TeachingOverlay
          {...help.overlay}
          onClose={guardDismiss(help.overlay.onClose)}
          position="bottom-right"
        />
      )}
    </>
  );
}
