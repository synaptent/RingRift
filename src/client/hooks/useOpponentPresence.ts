import { useMemo, useRef, useState } from 'react';
import { toast } from 'react-hot-toast';
import { countRingsInPlayForPlayer } from '../../shared/engine/core';
import type { GameState } from '../../shared/types/game';
import type { GamePlayerRoomEventPayload } from '../../shared/types/websocket';

export interface DisconnectedPlayer {
  id: string;
  username: string;
  /** Timestamp when disconnect was detected (ms since epoch). */
  disconnectedAt: number;
}

// Match the host's beaten-seat check. A buried ring still counts even when
// the player has nothing in hand and controls no stacks.
function isWatching(state: GameState | null, id: string) {
  if (!state || state.players.length < 3) return false;
  const seat = state.players.find((p) => p.id === id);
  if (seat?.ringsInHand !== 0) return false;
  // Incomplete stack data cannot establish that the seat has no rings.
  for (const stack of state.board.stacks.values()) {
    if (!Array.isArray(stack?.rings)) return false;
  }
  return countRingsInPlayForPlayer(state, seat.playerNumber) === 0;
}

export function useOpponentPresence() {
  const [disconnectedOpponents, setDisconnected] = useState<DisconnectedPlayer[]>([]);
  // Toasts live above the game page. Track both departures and returns even
  // when a socket event and the end of the game share a render batch.
  const notices = useRef(new Set<string>());
  const presence = useMemo(() => {
    function forget(id: string) {
      if (!notices.current.delete(id)) return;
      toast.remove(`disconnect-${id}`);
      setDisconnected((prev) => prev.filter((p) => p.id !== id));
    }

    return {
      forget,
      clear() {
        for (const id of notices.current) toast.remove(`disconnect-${id}`);
        notices.current.clear();
        setDisconnected([]);
      },
      reconcile(state: GameState) {
        for (const id of notices.current) {
          if (isWatching(state, id)) forget(id);
        }
      },
      disconnected(state: GameState | null, player: GamePlayerRoomEventPayload['data']['player']) {
        if (isWatching(state, player.id)) return false;
        notices.current.add(player.id);
        const entry = {
          id: player.id,
          username: player.username ?? 'Player',
          disconnectedAt: Date.now(),
        };
        setDisconnected((prev) => (prev.some((p) => p.id === player.id) ? prev : [...prev, entry]));
        return true;
      },
      reconnected(state: GameState | null, id: string) {
        if (isWatching(state, id)) return false;
        notices.current.add(id);
        setDisconnected((prev) => prev.filter((p) => p.id !== id));
        return true;
      },
    };
  }, []);
  return { disconnectedOpponents, presence };
}
