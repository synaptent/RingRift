import { useRef, useState, type FormEvent } from 'react';
import toast from 'react-hot-toast';
import { authApi } from '../services/api';
import { extractErrorCode, extractErrorMessage, isUnconfirmed } from '../utils/errorReporting';
import { readWithDeadline } from '../utils/replayRead';
import { storedAccount } from '../utils/tokenAccount';
import { Button } from './ui/Button';
import { Dialog } from './ui/Dialog';
import { InlineAlert } from './ui/InlineAlert';
import { Input } from './ui/Input';

/** Other refusals of a sign-in, such as an expired one, say nothing about the account. */
const isGone = (error: unknown) => extractErrorCode(error) === 'AUTH_ACCOUNT_DEACTIVATED';

/** Resolves once the account is gone. Otherwise the error says what is known. */
async function deleteAccount(userId: string): Promise<void> {
  try {
    await authApi.deleteAccount(userId);
  } catch (error) {
    // An earlier attempt whose answer got lost may have worked after all.
    if (isGone(error)) return;
    if (!isUnconfirmed(error) || storedAccount() !== userId) throw error;
    // The server may have deleted the account before the connection failed.
    // Look instead of asking again.
    const stillThere = await readWithDeadline(
      new AbortController(),
      'Profile request timed out.',
      (signal) => authApi.getProfile(signal, userId)
    ).then(
      (account) => (account.id === userId ? true : undefined),
      (readError: unknown) => (isGone(readError) ? false : undefined)
    );
    if (stillThere === false) return;
    throw new Error(
      stillThere
        ? 'Could not confirm the deletion. Your account still exists. Try again in a moment.'
        : 'Could not confirm the deletion. Reload the page to see if you are still signed in.'
    );
  }
}

const busyClasses = 'aria-disabled:cursor-not-allowed aria-disabled:opacity-55';

interface DeleteAccountDialogProps {
  userId: string;
  username: string;
  onClose: () => void;
  onDeleted: () => void;
}

/** Says what deleting the account does, and asks for the username as a second confirmation. */
export function DeleteAccountDialog({
  userId,
  username,
  onClose,
  onDeleted,
}: DeleteAccountDialogProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const titleRef = useRef<HTMLHeadingElement | null>(null);
  const deletingRef = useRef(false);
  const [typed, setTyped] = useState('');
  const [nameMissing, setNameMissing] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (deletingRef.current) return;
    setError(null);
    if (typed.trim().toLowerCase() !== username.toLowerCase()) {
      setNameMissing(true);
      inputRef.current?.focus();
      return;
    }
    // The request goes out for whoever is signed in now. A page restored by the
    // Back button can have missed that this is another account.
    if (storedAccount() !== userId) {
      setError('You are no longer signed in to this account here. Reload the page.');
      return;
    }
    deletingRef.current = true;
    setIsDeleting(true);
    try {
      await deleteAccount(userId);
      // onDeleted signs out the current tab. A late reply from the previous
      // account must never end a new sign-in.
      // A confirmed deactivation can itself clear the token on a 401.
      const current = storedAccount();
      if (current !== undefined && current !== userId) throw new Error('Your sign-in changed.');
      onDeleted();
    } catch (failure: unknown) {
      const current = storedAccount();
      if (current === userId) {
        setError(extractErrorMessage(failure, 'Could not delete the account. Please try again.'));
      } else if (current) {
        toast.error('Your sign-in changed. Check the original account to confirm deletion.', {
          duration: 15_000,
        });
      } else {
        // The sign-in ended meanwhile, and this dialog goes away with the page.
        toast.error(
          'You were signed out, and we could not confirm the deletion. Sign in to see if your account still exists.',
          { duration: 15_000 }
        );
      }
    } finally {
      deletingRef.current = false;
      setIsDeleting(false);
    }
  };

  const close = () => {
    if (!deletingRef.current) onClose();
  };

  // While the request runs, the controls stay focusable so that the keyboard
  // and a screen reader keep their place in the dialog.
  return (
    <Dialog
      isOpen
      onClose={close}
      role="alertdialog"
      labelledBy="delete-account-title"
      describedBy="delete-account-description"
      initialFocusRef={titleRef}
      className="mx-4 max-h-[90vh] w-full max-w-md overflow-y-auto rounded-2xl bg-raised p-6 text-ink shadow-xl"
    >
      <form onSubmit={handleSubmit} noValidate className="space-y-4">
        {/* Focus starts here: on a phone, a focused button would scroll the warning away. */}
        <h2
          ref={titleRef}
          id="delete-account-title"
          tabIndex={-1}
          className="font-display text-xl font-bold outline-none"
        >
          Delete your account?
        </h2>
        <div id="delete-account-description" className="space-y-3 text-soft">
          <p>This can’t be undone, and nobody can bring the account back.</p>
          <ul className="list-disc space-y-2 pl-5">
            <li>You are signed out on all your devices and can’t sign in again.</li>
            <li>
              Finished games stay for your opponents. They show “Deleted Player” instead of your
              name.
            </li>
            <li>Unfinished games against other people go on without you, and you can lose them.</li>
            <li>
              After 30 days, the rest of your account is removed for good, with your chat messages
              and rating history.
            </li>
          </ul>
        </div>
        <div>
          <label htmlFor="delete-account-username" className="mb-1 block font-medium">
            To confirm, type your username: <strong className="inline-block">{username}</strong>
          </label>
          <Input
            ref={inputRef}
            id="delete-account-username"
            type="text"
            value={typed}
            onChange={(event) => {
              setTyped(event.target.value);
              setNameMissing(false);
            }}
            readOnly={isDeleting}
            invalid={nameMissing}
            aria-invalid={nameMissing}
            aria-describedby={nameMissing ? 'delete-account-username-error' : undefined}
            autoComplete="off"
            autoCapitalize="none"
            autoCorrect="off"
            spellCheck={false}
          />
        </div>
        {nameMissing && (
          <InlineAlert id="delete-account-username-error">
            This is not your username. Type {username} to delete the account.
          </InlineAlert>
        )}
        {error && <InlineAlert>{error}</InlineAlert>}
        <div className="flex flex-wrap justify-end gap-3">
          <Button
            variant="secondary"
            onClick={close}
            aria-disabled={isDeleting}
            className={busyClasses}
          >
            Keep my account
          </Button>
          <Button type="submit" variant="danger" aria-disabled={isDeleting} className={busyClasses}>
            {isDeleting ? 'Deleting…' : 'Delete my account'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
