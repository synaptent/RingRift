import { useEffect, useRef, type FormEvent } from 'react';
import { Button } from '../ui/Button';
import { Input } from '../ui/Input';

export interface ChatPanelProps {
  messages: ReadonlyArray<{ sender: string; text: string }>;
  draft: string;
  onDraftChange: (text: string) => void;
  onSend: (event: FormEvent) => void;
}

/** Messages between the people at the table and anyone watching. */
export function ChatPanel({ messages, draft, onDraftChange, onSend }: ChatPanelProps) {
  const log = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [messages.length]);

  return (
    <section aria-label="Chat" className="grid gap-2 pb-3" data-testid="game-chat">
      <h2 className="text-xl">Chat</h2>
      <div
        ref={log}
        role="log"
        aria-label="Messages"
        className="grid max-h-40 gap-1 overflow-y-auto text-base"
      >
        {messages.length === 0 ? (
          <p className="text-soft">No messages yet.</p>
        ) : (
          messages.map((message, index) => (
            <p key={index} className="wrap-anywhere">
              <b>{message.sender}:</b> {message.text}
            </p>
          ))
        )}
      </div>
      <form
        onSubmit={onSend}
        onKeyDown={(event) => {
          // A refused message stays editable. Don't retry it on a held Enter.
          if (
            event.key === 'Enter' &&
            event.repeat &&
            !event.nativeEvent.isComposing &&
            event.nativeEvent.keyCode !== 229
          ) {
            event.preventDefault();
          }
        }}
        className="flex gap-2"
      >
        <Input
          type="text"
          value={draft}
          onChange={(event) => onDraftChange(event.target.value)}
          placeholder="Type a message"
          aria-label="Chat message"
          className="min-w-0 flex-1"
        />
        <Button type="submit" variant="secondary">
          Send
        </Button>
      </form>
    </section>
  );
}
