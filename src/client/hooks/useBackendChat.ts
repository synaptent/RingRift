/**
 * @fileoverview useBackendChat Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for backend game chat.
 * It manages chat input state and submission, not game rules.
 *
 * This adapter:
 * - Tracks chat input text state
 * - Provides form submission handler
 * - Wraps the chat messages from useGameActions
 *
 * @see docs/architecture/BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md
 */

import { useState, useCallback, useLayoutEffect, useMemo, useRef } from 'react';
import type { FormEvent } from 'react';
import { toast } from 'react-hot-toast';
import { ChatMessagePayloadSchema } from '../../shared/validation/websocketSchemas';

/**
 * Chat message structure.
 */
export interface ChatMessage {
  sender: string;
  text: string;
}

/**
 * Return type for useBackendChat hook.
 */
export interface UseBackendChatReturn {
  /** Current chat input value */
  chatInput: string;
  /** Set the chat input value */
  setChatInput: (input: string) => void;
  /** Chat messages from the backend */
  messages: ChatMessage[];
  /** Send a chat message */
  sendMessage: (text: string) => void;
  /** Handle form submission */
  handleSubmit: (e: FormEvent) => void;
}

/**
 * Custom hook for managing backend game chat state.
 *
 * Handles:
 * - Chat input text state
 * - Form submission with auto-clear
 * - Message sending wrapper
 *
 * Extracted from BackendGameHost to reduce component complexity.
 *
 * @param backendChatMessages - Messages from the backend (via useChatMessages)
 * @param sendChatMessage - Function to send messages (via useChatMessages)
 * @param scope - Route and viewer that own the draft, independent of reconnects.
 * @returns Object with chat state and actions
 */
export function useBackendChat(
  backendChatMessages: ChatMessage[],
  sendChatMessage: (text: string) => boolean | void,
  scope?: { gameId: string; viewerId: string | undefined }
): UseBackendChatReturn {
  const gameId = scope?.gameId;
  const viewerId = scope?.viewerId;
  const owner = useMemo(() => ({ gameId, viewerId }), [gameId, viewerId]);
  const active = useRef<typeof owner | null>(null);
  const [draft, setDraft] = useState({ owner, text: '' });
  // Never show the old text, even on the render before the host changes rooms.
  const chatInput = draft.owner === owner ? draft.text : '';
  useLayoutEffect(() => {
    active.current = owner;
    setDraft((previous) => (previous.owner === owner ? previous : { owner, text: '' }));
    return () => {
      active.current = null;
    };
  }, [owner]);

  const setChatInput = useCallback(
    (text: string) => {
      if (active.current === owner) setDraft({ owner, text });
    },
    [owner]
  );

  const trySend = useCallback(
    (text: string) => {
      if (active.current !== owner) return false;
      const message = text.trim();
      if (!message) return false;
      const checked = ChatMessagePayloadSchema.shape.text.safeParse(message);
      if (!checked.success) {
        toast.error(checked.error.issues[0]?.message ?? 'Check the message and try again.', {
          id: 'chat-validation',
        });
        return false;
      }
      // Keep refused messages editable for retry. Legacy callbacks return void.
      return sendChatMessage(checked.data) !== false;
    },
    [sendChatMessage, owner]
  );

  const handleSubmit = useCallback(
    (e: FormEvent) => {
      e.preventDefault();
      if (trySend(chatInput)) setChatInput('');
    },
    [chatInput, trySend, setChatInput]
  );

  return {
    chatInput,
    setChatInput,
    messages: backendChatMessages,
    sendMessage: trySend,
    handleSubmit,
  };
}

export default useBackendChat;
