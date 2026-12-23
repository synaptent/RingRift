/**
 * Unit tests for useBackendChat hook
 *
 * Tests cover:
 * - Initial state values
 * - Chat input state management
 * - Form submission handling
 * - Direct message sending
 * - Empty message filtering
 *
 * @jest-environment jsdom
 */

import { toast } from 'react-hot-toast';
import { ChatMessagePayloadSchema } from '../../src/shared/validation/websocketSchemas';
import { renderHook, act } from '@testing-library/react';
import { useBackendChat } from '../../src/client/hooks/useBackendChat';
import type { ChatMessage } from '../../src/client/hooks/useBackendChat';

jest.mock('react-hot-toast', () => ({ toast: { error: jest.fn() } }));

describe('useBackendChat', () => {
  // Helper to create mock messages
  const createMessages = (count: number): ChatMessage[] =>
    Array.from({ length: count }, (_, i) => ({
      sender: `Player${i + 1}`,
      text: `Message ${i + 1}`,
    }));

  describe('Initial state', () => {
    it('should initialize with empty chat input', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      expect(result.current.chatInput).toBe('');
    });

    it('should return provided messages array', () => {
      const messages = createMessages(3);
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat(messages, sendChatMessage));

      expect(result.current.messages).toBe(messages);
      expect(result.current.messages).toHaveLength(3);
    });

    it('should handle empty messages array', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      expect(result.current.messages).toEqual([]);
    });
  });

  describe('Chat input management', () => {
    it('should update chat input value', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.setChatInput('Hello world');
      });

      expect(result.current.chatInput).toBe('Hello world');
    });

    it('should clear chat input', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.setChatInput('Some text');
      });
      expect(result.current.chatInput).toBe('Some text');

      act(() => {
        result.current.setChatInput('');
      });

      expect(result.current.chatInput).toBe('');
    });
  });

  describe('chat length', () => {
    const submit = () => ({ preventDefault: jest.fn() }) as unknown as React.FormEvent;
    const accepts = (text: string) =>
      ChatMessagePayloadSchema.safeParse({ gameId: 'a', text }).success;
    beforeEach(() => jest.clearAllMocks());

    it.each([
      ['ASCII', 'x'.repeat(500)],
      ['emoji', '🙂'.repeat(500)],
    ])('keeps the entire over-limit %s draft and sends the correction', (_, limit) => {
      const send = jest.fn();
      const { result } = renderHook(() => useBackendChat([], send));
      const draft = '  ' + limit + 'x  ';
      expect(accepts(draft.trim())).toBe(false);
      act(() => result.current.setChatInput(draft));
      act(() => result.current.handleSubmit(submit()));
      expect(result.current.chatInput).toBe(draft);
      expect(send).not.toHaveBeenCalled();
      expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('500'), expect.anything());

      expect(accepts(limit)).toBe(true);
      act(() => result.current.setChatInput(limit));
      act(() => result.current.handleSubmit(submit()));
      expect(send).toHaveBeenCalledTimes(1);
      expect(send).toHaveBeenCalledWith(limit);
      expect(result.current.chatInput).toBe('');
    });

    it.each([
      ['null', 'a\0b'],
      ['high surrogate', 'a\uD83Db'],
      ['low surrogate', 'a\uDE00b'],
    ])('retains invalid message text containing a %s for correction', (_, text) => {
      const send = jest.fn();
      const { result } = renderHook(() => useBackendChat([], send));
      const draft = '  ' + text + ' ';
      act(() => result.current.setChatInput(draft));
      act(() => result.current.handleSubmit(submit()));
      expect(send).not.toHaveBeenCalled();
      expect(result.current.chatInput).toBe(draft);
      expect(toast.error).toHaveBeenCalledWith(
        expect.stringMatching(/character/i),
        expect.anything()
      );

      const corrected = '🙂\n👩‍💻';
      act(() => result.current.setChatInput(corrected));
      act(() => result.current.handleSubmit(submit()));
      expect(send).toHaveBeenCalledTimes(1);
      expect(send).toHaveBeenCalledWith(corrected);
      expect(result.current.chatInput).toBe('');
    });

    it('measures and sends only the trimmed text', () => {
      const send = jest.fn();
      const { result } = renderHook(() => useBackendChat([], send));
      const text = 'x'.repeat(498);
      const draft = text + '     ';
      expect(accepts(draft)).toBe(false);
      expect(accepts(text)).toBe(true);
      act(() => result.current.setChatInput(draft));
      act(() => result.current.handleSubmit(submit()));
      expect(send).toHaveBeenCalledWith(text);
      expect(result.current.chatInput).toBe('');
      expect(toast.error).not.toHaveBeenCalled();
    });

    it('applies the same limit to direct sends without changing the draft', () => {
      const send = jest.fn();
      const { result } = renderHook(() => useBackendChat([], send));
      act(() => result.current.setChatInput('separate draft'));
      act(() => result.current.sendMessage('x'.repeat(501)));
      expect(send).not.toHaveBeenCalled();
      act(() => result.current.sendMessage('  ok  '));
      expect(send).toHaveBeenCalledWith('ok');
      expect(result.current.chatInput).toBe('separate draft');
    });
  });

  describe('Form submission', () => {
    it('should send message on form submit', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.setChatInput('Hello');
      });

      const mockEvent = {
        preventDefault: jest.fn(),
      } as unknown as React.FormEvent;

      act(() => {
        result.current.handleSubmit(mockEvent);
      });

      expect(mockEvent.preventDefault).toHaveBeenCalled();
      expect(sendChatMessage).toHaveBeenCalledWith('Hello');
    });

    it('should clear input after form submit', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.setChatInput('Hello');
      });

      const mockEvent = {
        preventDefault: jest.fn(),
      } as unknown as React.FormEvent;

      act(() => {
        result.current.handleSubmit(mockEvent);
      });

      expect(result.current.chatInput).toBe('');
    });

    it('should not send empty message on form submit', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      const mockEvent = {
        preventDefault: jest.fn(),
      } as unknown as React.FormEvent;

      act(() => {
        result.current.handleSubmit(mockEvent);
      });

      expect(mockEvent.preventDefault).toHaveBeenCalled();
      expect(sendChatMessage).not.toHaveBeenCalled();
    });

    it('should not send whitespace-only message on form submit', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.setChatInput('   ');
      });

      const mockEvent = {
        preventDefault: jest.fn(),
      } as unknown as React.FormEvent;

      act(() => {
        result.current.handleSubmit(mockEvent);
      });

      expect(sendChatMessage).not.toHaveBeenCalled();
    });
  });

  describe('Direct message sending', () => {
    it('should send message directly via sendMessage', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.sendMessage('Direct message');
      });

      expect(sendChatMessage).toHaveBeenCalledWith('Direct message');
    });

    it('should not send empty message via sendMessage', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.sendMessage('');
      });

      expect(sendChatMessage).not.toHaveBeenCalled();
    });

    it('should not send whitespace-only message via sendMessage', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      act(() => {
        result.current.sendMessage('   ');
      });

      expect(sendChatMessage).not.toHaveBeenCalled();
    });
  });

  describe('Messages prop updates', () => {
    it('should reflect updated messages array', () => {
      const sendChatMessage = jest.fn();
      const initialMessages = createMessages(2);

      const { result, rerender } = renderHook(
        ({ messages }) => useBackendChat(messages, sendChatMessage),
        { initialProps: { messages: initialMessages } }
      );

      expect(result.current.messages).toHaveLength(2);

      const updatedMessages = createMessages(5);
      rerender({ messages: updatedMessages });

      expect(result.current.messages).toHaveLength(5);
    });

    it('should maintain chat input across message updates', () => {
      const sendChatMessage = jest.fn();
      const initialMessages = createMessages(2);

      const { result, rerender } = renderHook(
        ({ messages }) => useBackendChat(messages, sendChatMessage),
        { initialProps: { messages: initialMessages } }
      );

      act(() => {
        result.current.setChatInput('Typing...');
      });

      const updatedMessages = createMessages(5);
      rerender({ messages: updatedMessages });

      expect(result.current.chatInput).toBe('Typing...');
    });
  });

  describe('draft ownership', () => {
    const original = { gameId: 'one', viewerId: 'first' as string | undefined };
    const event = () => ({ preventDefault: jest.fn() }) as unknown as React.FormEvent;
    it.each([
      ['another game', { ...original, gameId: 'two' }],
      ['another viewer', { ...original, viewerId: 'second' }],
      ['a guest', { ...original, viewerId: undefined }],
    ] as const)('retires unsent text and stale actions for %s', (_name, replacement) => {
      const send = jest.fn();
      const rendered: string[] = [];
      const { result, rerender } = renderHook(
        (scope: typeof original) => {
          const chat = useBackendChat([], send, scope);
          rendered.push(chat.chatInput);
          return chat;
        },
        { initialProps: original }
      );
      act(() => result.current.setChatInput('unsent'));
      const first = result.current;
      rendered.length = 0;
      rerender(replacement);
      expect(rendered).not.toContain('unsent');
      expect(result.current.chatInput).toBe('');
      act(() => result.current.handleSubmit(event()));
      expect(send).not.toHaveBeenCalled();
      act(() => result.current.setChatInput('new draft'));
      act(() => {
        first.handleSubmit(event());
        first.sendMessage('late');
        first.setChatInput('late edit');
      });
      expect(send).not.toHaveBeenCalled();
      expect(result.current.chatInput).toBe('new draft');
      rerender(original);
      act(() => first.handleSubmit(event()));
      expect(result.current.chatInput).toBe('');
      expect(send).not.toHaveBeenCalled();
    });

    it('preserves a draft through new messages and uses the current sender until unmount', () => {
      const old = jest.fn();
      const current = jest.fn();
      const { result, rerender, unmount } = renderHook(
        (send) => useBackendChat(createMessages(2), send, { ...original }),
        { initialProps: old }
      );
      act(() => result.current.setChatInput('ready'));
      rerender(current);
      expect(result.current.chatInput).toBe('ready');
      const last = result.current;
      act(() => result.current.handleSubmit(event()));
      expect(result.current.chatInput).toBe('');
      unmount();
      last.handleSubmit(event());
      last.sendMessage('after exit');
      expect(old).not.toHaveBeenCalled();
      expect(current).toHaveBeenCalledTimes(1);
      expect(current).toHaveBeenCalledWith('ready');
    });
  });

  describe('Multiple submissions', () => {
    it('should handle multiple form submissions', () => {
      const sendChatMessage = jest.fn();
      const { result } = renderHook(() => useBackendChat([], sendChatMessage));

      const mockEvent = {
        preventDefault: jest.fn(),
      } as unknown as React.FormEvent;

      // First submission
      act(() => {
        result.current.setChatInput('First');
      });
      act(() => {
        result.current.handleSubmit(mockEvent);
      });

      // Second submission
      act(() => {
        result.current.setChatInput('Second');
      });
      act(() => {
        result.current.handleSubmit(mockEvent);
      });

      expect(sendChatMessage).toHaveBeenCalledTimes(2);
      expect(sendChatMessage).toHaveBeenNthCalledWith(1, 'First');
      expect(sendChatMessage).toHaveBeenNthCalledWith(2, 'Second');
    });
  });
});
