# Changelog

All notable changes to RingRift will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **New games score points.** A turn scores the rings you eliminated times the stacks you control when it ends, on every
  board.
- **Three rulesets on 8×8 and Hex8: Simple, Skilled and Expert**, each the same for two, three and four players. They differ in
  when a stack may leave a ring behind, which stack may pay for a claim and when a player may recover. New games are Skilled,
  the guided first game is Simple.
- On the other boards **a territory claim must leave you a stack**. The earlier rule is the option "Sudden death" there.
- **Half of the board is enough to win by territory** with two players, if the opponent owns less.
- "Classic" games with the earlier rules can still be chosen. Existing games and replays keep the rules they were
  started with.
- See `docs/rules/STANDARD_RULES.md` for the numbers and for what is still provisional.
- Placing one ring and losing it on a marker is not a real move, and a full round without a real move ends the game. The lost ring counts toward that ending only if the player had no real
  move (RR-CANON-R174).
- **Rules documents only, not yet in the game:** with three and four players more than 2/5 or 1/3 of the board will win by
  territory, without "more than all others together", and a region can be claimed only if at most one player has stacks in it
  (RR-CANON-R064 and R147). With two players nothing changes. A 10×10 board is listed as a tested option.
- The rulebooks, in-game lessons and code comments no longer give the earlier rules as today's, and practice positions
  that use the classic rules say so.

### Fixed

- With points, the player after one who left on their own turn no longer starts from the leaver's ring count.

## [0.1.0-beta] - 2025-12-17

### Added

**Game Engine**

- Complete implementation of all 7 canonical turn phases (+ terminal `game_over`)
- Support for 4 board types: 8×8 square, 19×19 square, hex8 (61 spaces), and hexagonal (469 spaces)
- Support for 2-4 players with any mix of humans and AI
- Ring stacking mechanics with capture chains
- Line formation and territory processing
- Three victory conditions: Ring Elimination, Territory Control, Last Player Standing
- Recovery actions for players who lose all stacks
- Forced elimination for blocked players

**AI System**

- 10 AI difficulty levels from random to neural network-guided
- NNUE-style neural network for value and policy prediction
- MCTS integration with policy guidance
- Minimax with alpha-beta pruning
- GPU-accelerated parallel game generation for self-play
- Curriculum learning and difficulty mixing

**Multiplayer**

- Real-time WebSocket-based gameplay
- Spectator mode for watching games
- Chat system
- Game lobby with matchmaking
- Elo-based rating system and leaderboards

**Infrastructure**

- TypeScript shared engine (single source of truth)
- Python AI service with rules parity (90 contract vectors, 100% match)
- PostgreSQL database with Prisma ORM
- Redis for session management and caching
- Docker Compose for local development and production
- Prometheus/Grafana monitoring stack

**Documentation**

- Complete rulebook (`docs/rules/COMPLETE_RULES.md`)
- Canonical specification (`RULES_CANONICAL_SPEC.md`, v1.0)
- Compact implementation spec (`docs/rules/COMPACT_RULES.md`)
- Human-friendly rules summary (`docs/rules/HUMAN_RULES.md`)
- API documentation with Swagger
- Contributing guidelines

### Technical Notes

- 10,249 TypeScript tests across 597 suites
- 1,824 Python tests
- ~69% line coverage
- Canonical rules IDs (RR-CANON-RXXX) for formal verification

### Known Limitations

- No hosted demo yet (local setup required)
- Mobile UI not optimized
- AI response time can be slow at highest difficulty levels
- No tournament mode

---

## Release Types

- **Major versions** (X.0.0): Breaking changes to game rules or API
- **Minor versions** (0.X.0): New features, backwards compatible
- **Patch versions** (0.0.X): Bug fixes and minor improvements
- **Pre-release** (-alpha, -beta, -rc): Testing releases before stable
