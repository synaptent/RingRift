import { matchingTier, readLevels } from './aiLevels';
import type { BoardType, CreateGameRequest } from '../../shared/types/game';

type Mode = 'service' | 'local_heuristic';
/** Await an explicit choice without blocking the browser or starting a game clock. */
export function chooseLocalAI(
  message: string,
  alternative: string,
  signal?: AbortSignal,
  allowNativeConfirm = true,
  action = 'Play a weaker opponent'
): Promise<boolean> {
  if (signal?.aborted) return Promise.resolve(false);
  const dialog = document.createElement('dialog');
  if (!dialog.showModal && allowNativeConfirm) {
    try {
      return Promise.resolve(window.confirm(`${message} ${action}?`) === true);
    } catch {
      // Some browsers block native prompts. Keep both choices available in the page.
    }
  }
  dialog.className =
    'm-auto w-11/12 max-w-sm rounded-xl border-2 border-line bg-raised p-6 text-ink shadow-xl backdrop:bg-black/70';
  dialog.setAttribute('aria-label', 'Choose your opponent');
  const title = document.createElement('h2');
  title.textContent = 'Choose your opponent';
  title.className = 'mb-2 text-2xl';
  const copy = document.createElement('p');
  copy.textContent = message;
  copy.className = 'mb-4 text-base';
  dialog.append(title, copy);
  for (const [value, label] of [
    ['back', alternative],
    ['local', action],
  ]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.className =
      'mt-2 block min-h-11 w-full rounded-xl border-2 border-soft px-4 py-2 font-display font-bold hover:bg-ground';
    button.value = value;
    dialog.append(button);
  }
  return new Promise((resolve) => {
    let panel: HTMLElement = dialog;
    const finish = (accepted: boolean) => {
      signal?.removeEventListener('abort', cancel);
      dialog.onclose = null;
      panel.remove();
      resolve(!signal?.aborted && accepted);
    };
    const cancel = () => finish(false);
    signal?.addEventListener('abort', cancel, { once: true });
    dialog.onclose = () => finish(dialog.returnValue === 'local');
    for (const button of dialog.querySelectorAll('button')) {
      button.onclick = () => {
        if (!panel.isConnected) return;
        if (panel === dialog) dialog.close(button.value);
        else finish(button.value === 'local');
      };
    }
    if (dialog.showModal) {
      document.body.append(dialog);
      try {
        dialog.showModal();
        return;
      } catch {
        dialog.remove();
        dialog.onclose = null;
      }
    }
    if (signal?.aborted) return cancel();

    // The same decision can come from a follow-up action in an unfinished turn.
    // Keep that action pending and let the player decide on the page.
    panel = document.createElement('div');
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-label', 'Choose your opponent');
    panel.className = `fixed inset-x-0 top-4 z-50 max-h-[90vh] overflow-y-auto ${dialog.className}`;
    panel.replaceChildren(...Array.from(dialog.childNodes));
    panel.onkeydown = (event) => {
      if (event.key === 'Escape') cancel();
    };
    document.body.append(panel);
    panel.querySelector('button')?.focus();
  });
}

export async function checkOpponents(
  board: BoardType,
  count: number,
  levels: number[],
  calibration = false,
  signal?: AbortSignal
): Promise<Mode | null> {
  if (signal?.aborted) return null;
  if (!levels.length) return 'service';
  const requested = [...new Set(levels)];
  const checks = await Promise.all(
    requested.map(async (level) => {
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
        return (
          !controller.signal.aborted &&
          matchingTier(data, board, count, level)?.availability === 'available'
        );
      } catch {
        return false;
      } finally {
        clearTimeout(timer);
        signal?.removeEventListener('abort', cancel);
      }
    })
  );
  if (signal?.aborted) return null;
  const unavailable = requested.filter((_, i) => !checks[i]);
  if (!unavailable.length) return 'service';
  if (calibration)
    throw new Error(
      "That level can't play right now. This kind of game needs it at full strength."
    );
  // Setup selects one mode for the entire game. Count opponents, not
  // distinct health checks, and include those whose level passed.
  const multiple = levels.length > 1;
  const players =
    levels.length === 2 ? 'Both computer players' : `All ${levels.length} computer players`;
  const scope =
    unavailable.length < requested.length ? ', even those whose levels are available' : '';
  const offer = multiple
    ? `${players} will switch to simpler play for this game${scope}. They will play without a trained model and may be weaker.`
    : 'You can play against a much simpler opponent instead.';
  const accepted = await chooseLocalAI(
    `Level ${unavailable.join(' and level ')} can't play on this board right now. ` + offer,
    'Back to setup',
    signal,
    true,
    multiple ? 'Switch all computer players' : undefined
  );
  return accepted ? 'local_heuristic' : null;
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
    const previous = this.pending;
    this.pending = new AbortController();
    previous.abort();
  }

  constructor(
    private readonly localOnly = false,
    private readonly movesPlayed: () => number = () => 0,
    private readonly seatFor?: (id: string) => number | undefined
  ) {}

  /** The same consent for a game that was taken back to an earlier move. */
  continueOn(
    movesPlayed: () => number,
    seatFor: (id: string) => number | undefined
  ): SandboxOpponents {
    const next = new SandboxOpponents(this.localOnly, movesPlayed, seatFor);
    this.local.forEach((move, id) => next.local.set(id, Math.min(move, movesPlayed())));
    return next;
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
