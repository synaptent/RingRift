import {
  RecoveryLineChoiceDialog,
  type RecoveryLineChoiceDialogProps,
} from './RecoveryLineChoiceDialog';
import { WayChoiceDialog } from './WayChoiceDialog';

/** Asks which move is meant when a click fits several: which way over a joined edge, or how to pay for a recovery. */
export function MoveChoiceDialog(props: RecoveryLineChoiceDialogProps) {
  return props.choices[0]?.direction ? (
    <WayChoiceDialog {...props} />
  ) : (
    <RecoveryLineChoiceDialog {...props} />
  );
}
