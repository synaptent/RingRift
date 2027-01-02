# GameSession.ts and websocket/server.ts: split design note (mission 1220)

> Status: proposal, written against branch HEAD 1eb1c39d8. No source change. All line numbers refer to that HEAD and will drift.
> Done since: step 1 (`src/server/websocket/rateLimits.ts`), step 4 (`src/server/websocket/ReconnectionRegistry.ts`; clean-up, a seat given up and a restart are pinned by `tests/unit/WebSocketServer.presenceCleanup.test.ts`) and step 5 (`src/server/websocket/handlers/`, replies pinned by `tests/unit/WebSocketServer.replies.test.ts`).
> Sizes: `src/server/game/GameSession.ts` 2,851 lines, `src/server/websocket/server.ts` 2,243 lines.

## 0. Summary

- The existing plan, `BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md`, is about the **client** file `src/client/pages/BackendGameHost.tsx`. It says nothing about either server file, so none of its steps is done or pending for them. It is stale in its own right: it claims 1,114 lines after Phase 3, and the file is now 1,595 lines (section 4).
- `ARCHITECTURAL_DEBT_ASSESSMENT.md` (last updated 2025-12-11) has no entry for GameSession or the websocket server.
- Both server files are already partly split: clocks live in `src/server/game/managers/ClockManager.ts`, AI in `src/server/game/ai/`, turn logic in `src/server/game/turn/`. What remains inside the two files is session orchestration plus several self-contained concerns with their own private state.
- Recommended first step: move the three socket rate limiters out of `server.ts` (section 5, step 1). They are about 170 lines, hold no reference to `this`, and change no timing or protocol.

## 1. Responsibility map

### 1.1 `src/server/game/GameSession.ts` (class `GameSession`, starts at src/server/game/GameSession.ts:187)

| #   | Cluster                                                                                                                             | Lines                                    | Size | Private state touched (approx. `this.` count)                                                               |
| --- | ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ---- | ----------------------------------------------------------------------------------------------------------- |
| A   | Fields, ctor, simple getters                                                                                                        | src/server/game/GameSession.ts:188-296   | 109  | declares all state below                                                                                    |
| B   | `initialize()`: DB load, players, engine, replay of history, fixtures, auto-start, first AI turn, watchdog                          | src/server/game/GameSession.ts:297-764   | 468  | gameEngine 22, io 6, playerIdToNumber 5, localOpponents 3, aiHostId 3, calibrationGame 3                    |
| C   | Engine selection, AI seat refresh, snapshots, status and diagnostics                                                                | src/server/game/GameSession.ts:765-947   | 183  | diagnosticsSnapshot 5, sessionStatus 4                                                                      |
| D   | Move entry points (socket, HTTP, by id), resign, abandonment                                                                        | src/server/game/GameSession.ts:948-1214  | 267  | gameEngine 10, persistenceFailed 4, rulesFacade 3                                                           |
| E   | Persistence, game end, clock-expiry result, broadcast, analysis evaluation                                                          | src/server/game/GameSession.ts:1215-1466 | 252  | restartClock 6, persistedMoveCount, finalResult, io 5                                                       |
| F   | AI turn: local opponent offer, fallback response, `maybePerformAITurn`, service timeout, rejected/no-move/fatal handling, telemetry | src/server/game/GameSession.ts:1467-2184 | 718  | aiRequestState 26, pendingAI 7, aiAbortController 6, savingOpponentDecision 5, diagnosticsSnapshot 6        |
| G   | Cancel, suspend for restart, terminate                                                                                              | src/server/game/GameSession.ts:2185-2276 | 92   | aiAbortController, aiRequestState, aiWatchdogHandle, restartClock, sessionCancellationSource                |
| H   | Decision-phase timeout (schedule, warn, expire, locked resolution)                                                                  | src/server/game/GameSession.ts:2277-2771 | 495  | the nine `decisionTimeout*` fields (src/server/game/GameSession.ts:255-263), wsHandler 3, fixtureMetadata 3 |
| I   | AI watchdog                                                                                                                         | src/server/game/GameSession.ts:2772-2851 | 80   | aiRequestState 7, lastAITurnCheck 5, aiWatchdogHandle 3, pendingAI, savingOpponentDecision                  |

Not in this class: spectators, reconnection, rate limiting and auth. Spectators are only a list inside `GameState` that `server.ts` reads and writes.

### 1.2 `src/server/websocket/server.ts` (class `WebSocketServer`, starts at src/server/websocket/server.ts:247)

| #   | Cluster                                                                                                        | Lines                                    | Size | State touched                                                                         |
| --- | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ---- | ------------------------------------------------------------------------------------- |
| a   | Rate limiters (chat, matchmaking, diagnostic ping) plus in-memory fallback maps                                | src/server/websocket/server.ts:56-245    | 190  | module-level `inMemory*Counters` (src/server/websocket/server.ts:73-75); no `this`    |
| b   | Constructor, stale-entry cleanup, shutdown                                                                     | src/server/websocket/server.ts:277-375   | 99   | cleanupTimer, shutdownPromise, draining, pendingReconnections, playerConnectionStates |
| c   | Auth middleware (token check, revocation)                                                                      | src/server/websocket/server.ts:376-472   | 97   | `io` only                                                                             |
| d   | `setupEventHandlers`: 16 `socket.on` registrations, each with inline validation and error mapping              | src/server/websocket/server.ts:473-1217  | 745  | emitError 39 calls, sessionManager, matchmakingService, userSockets                   |
| e   | Error helpers, pending-choice resume                                                                           | src/server/websocket/server.ts:1218-1324 | 107  | gameRooms 5, playerConnectionStates, pendingReconnections                             |
| f   | Join (players and spectators) and leave                                                                        | src/server/websocket/server.ts:1325-1551 | 227  | gameRooms 6, playerConnectionStates, pendingReconnections                             |
| g   | Move wrappers, HTTP move, chat                                                                                 | src/server/websocket/server.ts:1552-1685 | 134  | sessionManager 6                                                                      |
| h   | Disconnect, reconnection window, timeout to abandonment                                                        | src/server/websocket/server.ts:1686-1957 | 272  | playerConnectionStates 10, pendingReconnections 7, userSockets 3                      |
| i   | Public API for routes (seat refresh, resign, sendTo*, terminate sessions, diagnostics, lobby broadcast, stats) | src/server/websocket/server.ts:1958-2243 | 286  | userSockets 7, io 7, sessionManager 6                                                 |

Event handlers inside d, by line: join_game src/server/websocket/server.ts:493, matchmaking:join :567, ai_fallback_response :677, player_move :714, player_move_by_id :785, chat_message :850, diagnostic:ping :886, player_choice_response :934, rematch_request :1025, rematch_respond :1082, disconnect :1212.

## 2. Coupling

### GameSession

- Everything in F, G, H, I shares `aiRequestState`, `pendingAI`, `aiAbortController`, `sessionCancellationSource`. G cancels what F starts; I reads F's state and calls `maybePerformAITurn` (src/server/game/GameSession.ts:1560); H calls `maybePerformAITurn` after an auto-resolved decision, and `persistMove` (src/server/game/GameSession.ts:1215).
- D, E, F and H all go through `broadcastUpdate` (src/server/game/GameSession.ts:1317) and the `withLock` serialiser (src/server/game/GameSession.ts:279). Splitting must keep exactly one lock owner.
- `persistenceFailed` and `failSave` (src/server/game/GameSession.ts:209, 215) are read by D, F, G, H and I, so persistence is a cross-cutting guard, not a separable cluster.
- H is the best-isolated cluster: it owns nine private fields that nothing outside H writes, except `resetDecisionPhaseTimeout` (src/server/game/GameSession.ts:2288), called from E, F and G.
- Imports (about 40): `../../shared/engine`, state machines (`aiRequest`, `gameSession`), `../services/*` (AIServiceClient, GamePersistenceService, MetricsService, OrchestratorRolloutService, PythonRulesClient, hostedHistory, replayMetadata), `./GameEngine`, `./RulesBackendFacade`, `./ai/*`, `./testFixtures/decisionPhaseFixtures`, `../websocket/personalLobby`. It imports only the type `AuthenticatedSocket` from `../websocket/server` (src/server/game/GameSession.ts:37), which is a type-only cycle.
- Importers: `src/server/game/GameSessionManager.ts` is the only `src/` importer. In `tests/`, 29 files import it (22 `tests/unit/GameSession.*.test.ts`, `GameSessionManager.test.ts`, `WebSocketServer.sessionTermination.test.ts`, 5 under `tests/integration/`, `tests/unit/utils/rng.test.ts`). Many of them reach into private members with `(session as any)`, so renaming a private method breaks tests even though no public API moved.

### websocket/server.ts

- `gameRooms`, `userSockets`, `pendingReconnections` and `playerConnectionStates` are shared by b, e, f, h and i (31 `gameRooms/userSockets` lines; see src/server/websocket/server.ts:252-275). Disconnect (h) writes what join (f) reads: the reconnection key is created at src/server/websocket/server.ts:1807 and consumed at src/server/websocket/server.ts:1381.
- d is a thin switch around g, f, h and the rate limiters; only the matchmaking and rematch handlers carry real logic inline (src/server/websocket/server.ts:567-676, 1025-1211).
- Imports (23): `socket.io`, zod schemas, `../game/GameSessionManager`, `../game/RulesBackendFacade`, `../game/GameSaveError`, Prisma connection, redis, MetricsService, ChatPersistenceService, RematchService, PersistentMatchmakingService, `../middleware/auth`, `./personalLobby`.
- Importers in `src/`: `src/server/index.ts`, `src/server/routes/index.ts`, `routes/game.ts`, `routes/game/routeContext.ts`, `routes/user.ts`, `services/PersistentMatchmakingService.ts`. In `tests/`: 12 files (`WebSocketServer.*.test.ts` x9, `websocket.reconnection-timeout.config.test.ts`, `server.bootstrapFailures.test.ts`, `WebSocketPayloadValidation.test.ts`, plus `PersistentMatchmakingService*.test.ts`, `GameSession.spectator*.test.ts`, `GameSession.moveHandling.test.ts`, `GameSession.reconnectFlow.test.ts`).
- Cycle: server.ts imports GameSessionManager, which imports GameSession, which imports a type from server.ts, and `PersistentMatchmakingService` is imported by server.ts and imports it back. The ones to or from server.ts are type-only today (`PersistentMatchmakingService` uses `import type`); a split must not turn any of them into a value import.

## 3. Test coverage per cluster

Counts are files under `tests/` that mention the method or event (grep), including client tests where noted. A mention is not proof of assertion.

| Cluster                                            | Files                                                         | Main tests                                                                                    | Gap                                                                           |
| -------------------------------------------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| B initialize                                       | 11                                                            | `GameSession.init.branchCoverage`, `.setup.branchCoverage`, `.restoreReplay`                  | none                                                                          |
| C status and diagnostics                           | 9                                                             | `GameSession.gameSessionStatus`, `.aiDiagnostics`                                             | none                                                                          |
| D moves, resign, abandon                           | 10 / 3 / 9                                                    | `.moveHandling`, `.move.branchCoverage`, `.resignAndAbandon`, `.abandonmentFlow`              | resign by user id only in 3 files                                             |
| E `persistMove` / `persistAIMove`                  | 4                                                             | `.coreOperations`, `.aiOrchestrator.integration`                                              | `finishGameWithResult` and `handleTimeoutResult`: **0 files, no direct test** |
| E `evaluateAndBroadcastPosition`                   | 1                                                             | `.aiTimeoutAndAnalysis` (flag check only, line 329)                                           | evaluation and broadcast body not pinned                                      |
| F `maybePerformAITurn`                             | 16                                                            | `.aiOverlap`, `.aiRequestState`, `.ai.branchCoverage`, `.aiDeterminism`, `AIResilience`       | none                                                                          |
| F fallback offer / `respondToAIFallback`           | 4                                                             | `.aiRequestState`, `.restoreReplay`                                                           | socket event `ai_fallback_response`: **0 files**                              |
| F `handleAIFatalFailure`, no-move, rejected        | 2                                                             | `.aiFatalFailure`                                                                             | thin                                                                          |
| F telemetry                                        | 3                                                             | `.aiDiagnostics`                                                                              | thin                                                                          |
| G cancel, suspend, terminate                       | 14                                                            | `.sessionTerminateAICancellation`, `.aiChoiceCancellation`, `.lifecycle.branchCoverage`       | none                                                                          |
| H decision timeout                                 | 5 (+ 4 on the expiry path)                                    | `.decisionPhaseTimeout`, `.decisionTimeout.edgeCases`, `.reconnectDuringDecision`             | none                                                                          |
| I AI watchdog                                      | **1**                                                         | `.aiOverlap`                                                                                  | one file only; recovery branches not pinned                                   |
| a chat limiter                                     | 3 server-side                                                 | `WebSocketServer.errorPaths`, `WebSocketPayloadValidation`, `websocket.server.branchCoverage` | none                                                                          |
| a matchmaking limiter and `matchmaking:join/leave` | **0 server-side** (only client `LobbyPage`, `useMatchmaking`) | none                                                                                          | no direct test                                                                |
| a diagnostic ping limiter                          | 1 server-side (`WebSocketPayloadValidation`)                  |                                                                                               | thin                                                                          |
| c auth middleware                                  | 12                                                            | `WebSocketServer.authAndValidation.edgeCases`, `.authRevocation`                              | none                                                                          |
| f join, leave, spectators                          | 14 / 2                                                        | `GameSession.spectatorFlow`, `.spectatorLateJoin`, `WebSocketServer.errorPaths`               | leave: 2 files                                                                |
| h reconnection                                     | 7                                                             | `.reconnection-timeout.config`, `.connectionState`, `GameSession.reconnectFlow`               | none                                                                          |
| d rematch                                          | 2                                                             | `WebSocketServer.errorPaths`                                                                  | thin                                                                          |
| i `sendToUser/sendToGame`, diagnostics             | 2 / 1                                                         | `WebSocketServer.sessionTermination`                                                          | `getGameDiagnosticsForGame` 1 file                                            |
| b cleanup timer (`startStaleEntryCleanup`)         | **0**                                                         | none                                                                                          | no direct test                                                                |

## 4. Status of the existing plan

The plan `docs/architecture/BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md` (Doc Status 2025-12-25) targets `src/client/pages/BackendGameHost.tsx`.

| Plan item                                                                                            | Status                                                                             | Evidence                                                                                            |
| ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Phase 1: five hooks (`useBackendBoardSelection`, `BoardHandlers`, `GameStatus`, `Chat`, `Telemetry`) | done                                                                               | 8 `useBackend*` files in `src/client/hooks/`                                                        |
| Phase 2: promote three internal hooks                                                                | done                                                                               | same directory                                                                                      |
| Phase 3: `BackendBoardSection`, `BackendGameSidebar`                                                 | done                                                                               | `src/client/components/backend/` (plus `BackendTouchControlsPanel`, `WaitingRoom`, not in the plan) |
| Phase 4: shared components with Sandbox                                                              | not started (marked optional)                                                      | no shared component found                                                                           |
| Target ~600 lines, 1,114 after Phase 3                                                               | **stale**: the host is now 1,595 lines (`wc -l`), last touched by commit 1a6bec253 | the host grew after the plan                                                                        |
| Any step for `GameSession.ts` or `websocket/server.ts`                                               | not applicable: never planned                                                      | no mention in the plan or the debt assessment                                                       |

Conclusion: the server split in this note is new work, not a continuation. The plan's pattern (extract with tests kept green, one phase per PR) is worth reusing.

## 5. Proposed order (smallest risk first)

Each step is one PR, behaviour-preserving, with the old class keeping its public surface.

**Step 1 (do first): rate limiters to `src/server/websocket/rateLimits.ts`.**

- Moves src/server/websocket/server.ts:56-245 (constants, three counter maps, `checkChatRateLimit`, `checkMatchmakingRateLimit`, `checkDiagnosticRateLimit`). `server.ts` re-imports them; `AuthenticatedSocket` stays exported from `server.ts`, so the type is imported by the new file with `import type` only.
- Why first: no `this`, no timers, no shared maps with other clusters; a reviewer can diff it as a pure move in ten minutes.
- Pin before moving: a unit test for the matchmaking limiter (6th attempt in 60 s rejected, window reset) and the diagnostic limiter (61st ping in 10 s). Today there is none. Chat is already covered by `WebSocketServer.errorPaths`.
- Proves it: `WebSocketServer.errorPaths`, `WebSocketPayloadValidation`, `websocket.server.branchCoverage` and the new test.

**Step 2: AI watchdog to a small class in `src/server/game/ai/AIWatchdog.ts`.**

- Moves src/server/game/GameSession.ts:2772-2851 and fields `aiWatchdogHandle`, `lastAITurnCheck`. The class takes callbacks (`isIdle`, `triggerAITurn`, `isCancelled`) so it does not read GameSession's private state. G and B call `start()` and `stop()`.
- Pin first: three tests on timer behaviour with fake timers (stalled request recovers, idle does not retrigger, cancelled stops). Only `GameSession.aiOverlap` touches it today.
- Proves it: `GameSession.aiOverlap`, `.aiRequestState`, `.sessionTerminateAICancellation`.

**Step 3: decision-phase timeout to `src/server/game/DecisionPhaseTimeoutController.ts`.**

- Moves src/server/game/GameSession.ts:2277-2771 and the nine fields at src/server/game/GameSession.ts:255-263. `GameSession` keeps the public `getDecisionPhaseRemainingMs`, `resetDecisionPhaseTimeout` and `scheduleDecisionPhaseTimeout` wrappers, which `tests/` call. The controller receives `withLock`, a `broadcast` callback and read access to the engine through an interface, not the whole session.
- Pin first: the expiry path `handleDecisionPhaseTimedOutLocked` (src/server/game/GameSession.ts:2564-2771) is large; add one table test per choice kind recording the emitted payload and the resulting move before the move.
- Proves it: `GameSession.decisionPhaseTimeout`, `.decisionTimeout.edgeCases`, `.reconnectDuringDecision`, `.coreOperations`.

**Step 4: reconnection registry to `src/server/websocket/ReconnectionRegistry.ts`.**

- Moves `pendingReconnections`, `playerConnectionStates`, the cleanup at src/server/websocket/server.ts:314-348 and `handleDisconnect` / `handleReconnectionTimeout` (src/server/websocket/server.ts:1686-1957). `join` (f) calls `registry.consume(key)` instead of touching the map directly.
- Pin first: a test for `startStaleEntryCleanup` (no test today) and one for a disconnect during shutdown (`draining`).
- Proves it: `WebSocketServer.connectionState`, `.shutdown`, `.sessionTermination`, `websocket.reconnection-timeout.config`, `GameSession.reconnectFlow`.

**Step 5: event handlers by domain.**

- Split src/server/websocket/server.ts:473-1217 into `handlers/{matchmaking,rematch,chat,moves}.ts`, each `register(socket, deps)`. `setupEventHandlers` only calls them in the same order.
- Pin first: `matchmaking:join/leave` and `ai_fallback_response` have no server-side test; add them before moving. Event registration order must be asserted.
- Not recommended yet: the AI-turn cluster F (718 lines) and `initialize` B (468 lines). They share `aiRequestState`, `pendingAI` and the lock with most other clusters; split them only after steps 2 and 3 have reduced the shared surface.

## 6. Risks and how each step avoids them

| Risk                                  | Where                                                                                          | How avoided                                                                                                                                              |
| ------------------------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Game outcome change                   | D, E, F, H (move application, auto-resolved decisions)                                         | No step edits move application or rules calls. Step 3 moves code verbatim and adds a payload and move table test first.                                  |
| Timer or ordering change              | Steps 2, 3, 4 (setTimeout handles, lock order, generation counter `decisionTimeoutGeneration`) | Keep one `withLock` owner; keep the generation check inside the same function; tests use fake timers and assert the call order.                          |
| Socket protocol change                | Steps 1, 4, 5 (event names, payload shape, error codes from `emitError`)                       | Handlers move whole; event names and registration order asserted by a test; no schema file is touched.                                                   |
| Rate-limit semantic change            | Step 1                                                                                         | Module-level maps move with the functions, so there is still exactly one copy; the Redis path and in-memory fallback stay together.                      |
| Private-member tests break            | Steps 2, 3                                                                                     | Tests use `(session as any)`. Keep thin forwarding methods on `GameSession` with the same names until the tests are updated in a separate commit.        |
| Circular imports become value imports | All                                                                                            | New files import `AuthenticatedSocket` with `import type`; verify with `tsc --noEmit` and a grep for `from '../websocket/server'` in `src/server/game/`. |
| Hidden state loss                     | Step 4 (stale-entry cleanup and shutdown clear the same maps)                                  | Shutdown still clears the registry first; `shutdown` tests (`WebSocketServer.shutdown`) are in the proof list.                                           |
