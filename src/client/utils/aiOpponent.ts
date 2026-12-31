import { BEST_OF_TWO, matchingTier, readLevels } from './aiLevels';
import type { BoardType, CreateGameRequest, Player } from '../../shared/types/game';

type Mode = 'service' | 'local_heuristic';
type OpponentChoice = 'back' | 'retry' | 'local';

/** Await an explicit choice without blocking the browser or starting a game clock. */
export function chooseLocalAI(
  message: string,
  alternative: string,
  signal?: AbortSignal,
  allowNativeConfirm = true,
  action?: string
): Promise<boolean> {
  return askOpponent(
    message,
    alternative,
    signal,
    allowNativeConfirm ? 'confirm' : 'dialog',
    action
  ).then((choice) => choice === 'local');
}

function askOpponent(
  message: string,
  alternative: string,
  signal: AbortSignal | undefined,
  prompt: 'confirm' | 'dialog' | 'retry',
  action = 'Play a weaker opponent'
): Promise<OpponentChoice> {
  if (signal?.aborted) return Promise.resolve('back');
  const dialog = document.createElement('dialog');
  if (!dialog.showModal && prompt === 'confirm') {
    try {
      return Promise.resolve(window.confirm(`${message} ${action}?`) === true ? 'local' : 'back');
    } catch {
      // Some browsers block native prompts. Keep both choices available in the page.
    }
  }
  dialog.className =
    'm-auto w-11/12 max-w-sm @container wrap-anywhere rounded-xl border-2 border-line bg-raised p-[min(1.5rem,10vw)] text-ink shadow-xl backdrop:bg-black/70';
  dialog.className += ' [@media(max-height:480px)]:max-w-2xl [@media(max-height:480px)]:p-3';
  dialog.setAttribute('aria-label', 'Choose your opponent');
  const title = document.createElement('h2');
  title.textContent = 'Choose your opponent';
  title.className = 'mb-2 text-2xl focus:outline-none';
  const copy = document.createElement('p');
  copy.textContent = message;
  copy.className = 'mb-4 text-base';
  dialog.append(title, copy);
  const choices =
    prompt === 'retry'
      ? [
          ['retry', 'Try again'],
          ['local', action],
          ['back', alternative],
        ]
      : [
          ['back', alternative],
          ['local', action],
        ];
  // Three 9rem buttons and two half-rem gaps fit at the original 520px
  // phone width. Stack them when larger text needs more room.
  const actions = document.createElement('div');
  actions.className = 'gap-2 [@media(max-height:480px)]:@min-[28rem]:flex';
  dialog.append(actions);
  for (const [value, label] of choices) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.className =
      'mt-2 block min-h-11 w-full rounded-xl border-2 border-soft px-4 py-2 font-display font-bold hover:bg-ground';
    button.value = value;
    button.dataset.rematchChoice = '';
    actions.append(button);
  }
  return new Promise((resolve) => {
    const opener = document.activeElement;
    let panel: HTMLElement = dialog;
    let resize: ResizeObserver | undefined;
    const finish = (value: string) => {
      signal?.removeEventListener('abort', cancel);
      resize?.disconnect();
      document.body.removeEventListener('keydown', onBodyKeyDown);
      dialog.onclose = null;
      const hadFocus = panel.contains(document.activeElement);
      panel.remove();
      if (
        hadFocus &&
        opener instanceof HTMLElement &&
        opener.isConnected &&
        document.activeElement === document.body
      ) {
        opener.focus({ preventScroll: true });
      }
      if (signal?.aborted) return resolve('back');
      if (prompt === 'retry' && value === 'retry') return resolve('retry');
      resolve(value === 'local' ? 'local' : 'back');
    };
    const cancel = () => finish('back');
    signal?.addEventListener('abort', cancel, { once: true });
    dialog.onclose = () => finish(dialog.returnValue);
    // A failed retry may reopen the prompt while Enter or Escape is still held.
    const onChoiceKeyDown = (event: KeyboardEvent) => {
      event.stopPropagation();
      if (event.repeat && (event.key === 'Enter' || event.key === 'Escape' || event.key === ' ')) {
        event.preventDefault();
      }
    };
    // Shift+Tab can leave a native prompt open with focus on the page.
    // Keep Escape native and don't send it or shortcuts to a dialog underneath.
    const onBodyKeyDown = (event: KeyboardEvent) => {
      if (dialog.open && event.target === document.body) onChoiceKeyDown(event);
    };
    const buttons = dialog.querySelectorAll('button');
    for (const button of buttons) {
      // Space activates on release. Require the press on this same choice.
      let spaceDown = false;
      button.onkeydown = (event) => {
        if (event.key === ' ' && !event.repeat) spaceDown = true;
      };
      button.onblur = () => {
        spaceDown = false;
      };
      button.onkeyup = (event) => {
        if (event.key !== ' ') return;
        if (!spaceDown) event.preventDefault();
        spaceDown = false;
      };
      button.onclick = () => {
        if (!panel.isConnected) return;
        if (panel === dialog) dialog.close(button.value);
        else finish(button.value);
      };
    }
    const focusPrompt = (card: HTMLElement) => {
      const focusTitle = () => {
        title.tabIndex = -1;
        title.focus({ preventScroll: true });
        card.scrollTop = 0;
      };
      // Rotation or larger type can leave Enter attached to a choice below the fold.
      if (typeof ResizeObserver !== 'undefined') {
        resize = new ResizeObserver(() => {
          const active = document.activeElement;
          if (!active || !actions.contains(active)) return;
          const view = card.getBoundingClientRect();
          const choice = active.getBoundingClientRect();
          if (choice.top >= view.top && choice.bottom <= view.bottom) return;
          if (card.scrollTop === 0) focusTitle();
          else active.scrollIntoView({ block: 'nearest' });
        });
        resize.observe(card);
        resize.observe(actions);
      }
      // Focusing a button first can scroll the entire explanation out of view.
      if (card.scrollHeight > card.clientHeight) {
        // A later button can overflow while the first is already visible and focused.
        const firstChoice = buttons[0];
        if (
          firstChoice &&
          document.activeElement === firstChoice &&
          card.scrollTop === 0 &&
          firstChoice.getBoundingClientRect().bottom <= card.getBoundingClientRect().bottom
        ) {
          return;
        }
        focusTitle();
      } else if (card !== dialog) {
        buttons[0]?.focus();
      }
    };
    if (dialog.showModal) {
      // Keep native Tab and Escape handling isolated from the result dialog underneath.
      dialog.onkeydown = onChoiceKeyDown;
      document.body.append(dialog);
      try {
        dialog.showModal();
        focusPrompt(dialog);
        document.body.addEventListener('keydown', onBodyKeyDown);
        return;
      } catch {
        dialog.remove();
        dialog.onclose = null;
      }
    }
    if (signal?.aborted) return cancel();

    // Match showModal when the browser cannot open it. Block taps on
    // the board and let replay timers see the pending choice as a modal.
    panel = document.createElement('div');
    panel.tabIndex = -1;
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'true');
    panel.setAttribute('aria-label', 'Choose your opponent');
    panel.className = 'fixed inset-0 z-50 flex overflow-y-auto overscroll-contain bg-black/70';
    const card = document.createElement('div');
    card.className = `max-h-[90vh] overflow-y-auto overscroll-contain ${dialog.className}`;
    card.replaceChildren(...Array.from(dialog.childNodes));
    panel.append(card);
    const first = buttons[0];
    const last = buttons[buttons.length - 1];
    panel.onkeydown = (event) => {
      onChoiceKeyDown(event);
      if (event.defaultPrevented) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        cancel();
      } else if (
        event.key === 'Tab' &&
        (document.activeElement === title ||
          document.activeElement === panel ||
          document.activeElement === (event.shiftKey ? first : last))
      ) {
        event.preventDefault();
        (event.shiftKey ? last : first)?.focus();
      }
    };
    document.body.append(panel);
    focusPrompt(card);
  });
}

// Declining leaves the previous game or recording in place when one is open.
const declineLabels = {
  setup: 'Back to setup',
  load: 'Keep current board',
  fork: 'Stay in replay',
  preset: 'Cancel new game',
  rematch: 'Cancel rematch',
};

export async function checkOpponents(
  board: BoardType,
  count: number,
  levels: number[],
  calibration = false,
  signal?: AbortSignal,
  context: keyof typeof declineLabels = 'setup'
): Promise<Mode | null> {
  if (signal?.aborted) return null;
  if (!levels.length) return 'service';
  const requested = [...new Set(levels)];
  const probe = async (level: number) => {
    const controller = new AbortController();
    const cancel = () => controller.abort();
    const timer = setTimeout(cancel, 20000);
    signal?.addEventListener('abort', cancel, { once: true });
    try {
      // Some readers can stay pending after abort, including while
      // decoding the response body. Release setup on either cancellation.
      const aborted = new Promise<null>((resolve) => {
        controller.signal.addEventListener('abort', () => resolve(null), { once: true });
      });
      const data = await Promise.race([
        readLevels(board, count, controller.signal, level),
        aborted,
      ]);
      if (controller.signal.aborted) return 'unreachable';
      return matchingTier(data, board, count, level)?.availability === 'available'
        ? 'available'
        : 'unavailable';
    } catch {
      return 'unreachable';
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', cancel);
    }
  };
  const multiple = levels.length > 1;
  // The check also fails while only the service for the computer players is
  // down, so a lost connection is just one possible reason.
  const unchecked = `Couldn't check whether the computer ${multiple ? 'players' : 'player'} can play right now. Try again in a moment. If that doesn't help, check your connection.`;
  // Recheck all requested levels only when the player explicitly asks to retry.
  while (!signal?.aborted) {
    const checks = await Promise.all(requested.map(probe));
    if (signal?.aborted) return null;
    const unavailable = requested.filter((_, i) => checks[i] === 'unavailable');
    const unreachable = checks.includes('unreachable');
    if (!unavailable.length && !unreachable) return 'service';
    if (calibration) {
      throw new Error(
        unreachable
          ? unchecked + ' This kind of game needs the chosen level at full strength.'
          : "That level can't play right now. This kind of game needs it at full strength."
      );
    }
    // Setup selects one mode for the entire game. Count opponents, not
    // distinct health checks, and include those whose level passed.
    const players =
      levels.length === 2 ? 'both computer players' : `all ${levels.length} computer players`;
    const scope = checks.includes('available') ? ', even those whose levels are available' : '';
    const offer = multiple
      ? `You can switch ${players} to simpler play for this game${scope}. They would play without a trained model and might be weaker.`
      : 'You can play against a much simpler opponent instead.';
    const message = unreachable
      ? unchecked + ' '
      : `Level ${unavailable.join(' and level ')} can't play on this board right now. `;
    const choice = await askOpponent(
      message + offer,
      declineLabels[context],
      signal,
      unreachable ? 'retry' : 'confirm',
      multiple ? 'Switch all computer players' : undefined
    );
    if (signal?.aborted || choice === 'back') return null;
    if (choice === 'local') return 'local_heuristic';
  }
  return null;
}

export async function prepareAIRequest(
  request: CreateGameRequest,
  signal?: AbortSignal
): Promise<void> {
  const ai = request.aiOpponents;
  if (!ai || ai.mode === 'local_heuristic') return;
  const mode = await checkOpponents(
    request.boardType,
    request.maxPlayers,
    ai.difficulty,
    request.isCalibrationGame,
    signal
  );
  if (signal?.aborted) return;
  if (!mode) throw new Error('Game not started. Choose another opponent or try again.');
  ai.mode = mode;
}

/** Leaving the board cancels a decision, without authorizing a local move. */
export class SandboxTurnCancelled extends Error {}

/** One instance per interactive board. Consent follows the AI identity across swaps. */
export class SandboxOpponents {
  private readonly local = new Map<string, number>();
  private pending = new AbortController();

  get signal(): AbortSignal {
    return this.pending.signal;
  }

  cancelPending(): void {
    // A player may return to this board. Keep the consent history.
    this.practice?.reset();
    const previous = this.pending;
    this.pending = new AbortController();
    previous.abort();
  }

  constructor(
    private readonly localOnly = false,
    private readonly movesPlayed: () => number = () => 0,
    private readonly seatFor?: (id: string) => number | undefined,
    readonly practice?: import('../sandbox/bestOfTwo').BestOfTwo
  ) {}

  /** The same consent for a game that was taken back to an earlier move. */
  continueOn(
    movesPlayed: () => number,
    seatFor: (id: string) => number | undefined
  ): SandboxOpponents {
    const next = new SandboxOpponents(this.localOnly, movesPlayed, seatFor, this.practice?.fresh());
    this.local.forEach((move, id) => next.local.set(id, Math.min(move, movesPlayed())));
    return next;
  }

  /** The seat with the opponent that really plays it, or undefined when a level does. */
  asPlayed(player: Player): Player | undefined {
    const localAfterMove = player.type === 'ai' ? this.localAfterMove(player.id) : undefined;
    if (localAfterMove === undefined) return undefined;
    return {
      ...player,
      ...(this.practice && { username: BEST_OF_TWO }),
      aiProfile: {
        mode: 'local_heuristic',
        difficulty: player.aiProfile?.difficulty ?? player.aiDifficulty ?? 4,
        localAfterMove,
      },
    };
  }

  localAfterMove(id: string): number | undefined {
    return this.localOnly ? 0 : this.local.get(id);
  }

  async request<T extends { fallbackReason?: string | null }>(
    id: string,
    level: number,
    request: () => Promise<T | null>,
    legal: (reply: T) => boolean
  ): Promise<T | null> {
    const signal = this.signal;
    let allowNativeConfirm = true;
    while (!this.localOnly && !this.local.has(id)) {
      const reply = await request();
      if (signal.aborted) throw new SandboxTurnCancelled();
      if (reply && !reply.fallbackReason && legal(reply)) return reply;
      // A swap moves the AI to another seat. Consent still follows its identity.
      const seat = this.seatFor?.(id);
      const who = seat === undefined ? 'The computer' : `Player ${seat}`;
      const accepted = await chooseLocalAI(
        `${who} (level ${level}) is not answering, so the game is waiting. You can try again, or play the rest against a much simpler opponent.`,
        `Try level ${level} again`,
        signal,
        allowNativeConfirm
      );
      // Native Cancel and a suppressed confirm both return false. A second
      // failure needs an actual button press before we contact the service again.
      allowNativeConfirm = false;
      if (signal.aborted) throw new SandboxTurnCancelled();
      if (accepted && !this.local.has(id)) this.local.set(id, this.movesPlayed());
    }
    return null;
  }
}
