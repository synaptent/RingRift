# Changelog

All notable changes to RingRift will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **New games score points.** A turn scores the rings you eliminated times the stacks you control when it ends, on every
  board. Two players on 8×8 start with 24 rings and play to 48.
- **On square boards a territory claim must leave you a stack.** The earlier rule is the option "Sudden death". Hex
  boards keep the earlier rule for now.
- "Classic" games with the earlier rules can still be chosen. Existing games and replays keep the rules they were
  started with.
- See `docs/rules/STANDARD_RULES.md` for the numbers and for what is still provisional.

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
