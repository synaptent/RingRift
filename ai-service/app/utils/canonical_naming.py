"""Canonical naming utilities for board types and config keys.

This module provides the SINGLE SOURCE OF TRUTH for board type naming
and configuration key formatting throughout the codebase.

CANONICAL BOARD TYPE VALUES:
    - square8    (8x8 board, 64 cells)
    - square19   (19x19 board, 361 cells)
    - hex8       (radius-4 hex, diameter 8, 61 cells) - comparable to square8
    - hexagonal  (radius-12 hex, diameter 24, 469 cells) - larger than square19

NAMING CONVENTION FOR HEX BOARDS:
    The number in hex board names refers to the "diameter" (2 * radius):
    - hex8 = radius 4, diameter 8, 61 cells
    - hex24 / fullhex / hexagonal = radius 12, diameter 24, 469 cells

    "fullhex" is a convenient alias for the largest hexagonal board.

CANONICAL CONFIG KEY FORMAT:
    {board_type}_{num_players}p
    Examples: square8_2p, hexagonal_4p, hex8_3p
"""

from __future__ import annotations

import re

from app.models import AI_BOARDS, BoardType, require_ai_board

__all__ = [
    # Canonical board type string constants (December 2025)
    # Use these instead of hardcoding "square8", etc.
    "BOARD_SQUARE8",
    "BOARD_SQUARE19",
    "BOARD_HEX8",
    "BOARD_HEXAGONAL",
    "ALL_BOARD_TYPES",
    # Config key utilities
    "CANONICAL_CONFIG_KEYS",
    "get_all_config_keys",
    "get_board_type_enum",
    "is_valid_board_type",
    "make_config_key",
    "normalize_board_type",
    "normalize_database_filename",
    "parse_config_key",
]

# =============================================================================
# Canonical Board Type String Constants (December 2025)
# =============================================================================
# Use these constants instead of hardcoding board type strings.
# They are derived from BoardType enum values for consistency.

BOARD_SQUARE8: str = BoardType.SQUARE8.value  # "square8"
BOARD_SQUARE19: str = BoardType.SQUARE19.value  # "square19"
BOARD_HEX8: str = BoardType.HEX8.value  # "hex8"
BOARD_HEXAGONAL: str = BoardType.HEXAGONAL.value  # "hexagonal"

# All canonical board types as a tuple (for iteration)
ALL_BOARD_TYPES: tuple[str, ...] = (BOARD_SQUARE8, BOARD_SQUARE19, BOARD_HEX8, BOARD_HEXAGONAL)


# Mapping of common aliases to canonical board type values
_BOARD_TYPE_ALIASES: dict[str, str] = {
    # Square 8x8 variants
    "square8": "square8",
    "sq8": "square8",
    "square_8": "square8",
    "square-8": "square8",
    "8x8": "square8",
    # Square 19x19 variants
    "square19": "square19",
    "sq19": "square19",
    "square_19": "square19",
    "square-19": "square19",
    "19x19": "square19",
    # Hex8 (small hex) variants
    "hex8": "hex8",
    "hex_8": "hex8",
    "hex-8": "hex8",
    "smallhex": "hex8",
    "small_hex": "hex8",
    # Hexagonal (large hex) variants - radius 12, diameter 24, 469 cells
    "hexagonal": "hexagonal",
    "hex": "hexagonal",
    "hex24": "hexagonal",  # Diameter convention (2 * radius 12 = 24)
    "hex_24": "hexagonal",
    "hex-24": "hexagonal",
    "largehex": "hexagonal",
    "large_hex": "hexagonal",
    "large-hex": "hexagonal",
    "bighex": "hexagonal",
    "big_hex": "hexagonal",
    "fullhex": "hexagonal",  # Full hex = hexagonal (largest hex board)
    "full_hex": "hexagonal",
    "full-hex": "hexagonal",
    "full hex": "hexagonal",  # With space (user-friendly form)
}


def normalize_board_type(board_type: str | BoardType) -> str:
    """Normalize a board type string to its canonical value.

    Args:
        board_type: Board type string or BoardType enum value.
            Accepts various formats: "square8", "sq8", "square_8", BoardType.SQUARE8

    Returns:
        Canonical board type string: "square8", "square19", "hex8", or "hexagonal"

    Raises:
        ValueError: If board_type cannot be normalized to a known value.

    Examples:
        >>> normalize_board_type("sq8")
        'square8'
        >>> normalize_board_type("hex")
        'hexagonal'
        >>> normalize_board_type(BoardType.HEX8)
        'hex8'
    """
    if isinstance(board_type, BoardType):
        require_ai_board(board_type)
        return board_type.value

    # Normalize to lowercase and strip whitespace
    normalized = str(board_type).lower().strip()

    # Check direct alias mapping
    if normalized in _BOARD_TYPE_ALIASES:
        return _BOARD_TYPE_ALIASES[normalized]

    # Try to match BoardType values and names (e.g., "SQUARE8" -> "square8")
    for bt in AI_BOARDS:
        if normalized in (bt.value, bt.name.lower()):
            return bt.value

    raise ValueError(
        f"Unknown board type: '{board_type}'. "
        f"Valid values: {', '.join(sorted(_BOARD_TYPE_ALIASES.keys()))}"
    )


def get_board_type_enum(board_type: str | BoardType) -> BoardType:
    """Convert a board type string to its BoardType enum value.

    Args:
        board_type: Board type string or BoardType enum.

    Returns:
        BoardType enum value.

    Raises:
        ValueError: If board_type cannot be converted.
    """
    if isinstance(board_type, BoardType):
        require_ai_board(board_type)
        return board_type

    canonical = normalize_board_type(board_type)
    return BoardType(canonical)


def make_config_key(board_type: str | BoardType, num_players: int) -> str:
    """Create a canonical config key from board type and player count.

    Args:
        board_type: Board type string or BoardType enum.
        num_players: Number of players (2-4).

    Returns:
        Canonical config key in format "{board_type}_{num_players}p"

    Raises:
        ValueError: If board_type is invalid or num_players out of range.

    Examples:
        >>> make_config_key("sq8", 2)
        'square8_2p'
        >>> make_config_key(BoardType.HEXAGONAL, 4)
        'hexagonal_4p'
    """
    if isinstance(num_players, bool) or not isinstance(num_players, int) or not 2 <= num_players <= 4:
        raise ValueError(f"num_players must be 2-4, got {num_players!r}")

    canonical = normalize_board_type(board_type)
    return f"{canonical}_{num_players}p"


def parse_config_key(config_key: str) -> tuple[str, int]:
    """Parse a config key into board type and player count.

    Note: Delegates parsing to canonical app.coordination.config_key module.
    Adds board type normalization for canonical naming consistency.

    Args:
        config_key: Config key string (e.g., "square8_2p", "hexagonal_4p")

    Returns:
        Tuple of (canonical_board_type, num_players)

    Raises:
        ValueError: If config_key format is invalid.

    Examples:
        >>> parse_config_key("square8_2p")
        ('square8', 2)
        >>> parse_config_key("hex8_3p")
        ('hex8', 3)
    """
    from app.coordination.config_key import ConfigKey

    result = ConfigKey.parse(config_key)
    if result is None:
        raise ValueError(
            f"Invalid config key format: '{config_key}'. "
            "Expected format: '{board_type}_{num_players}p'"
        )

    # Apply canonical normalization
    canonical = normalize_board_type(result.board_type)
    return canonical, result.num_players


def is_valid_board_type(board_type: str) -> bool:
    """Check if a string is a valid board type (canonical or alias).

    Args:
        board_type: String to check.

    Returns:
        True if valid, False otherwise.
    """
    try:
        normalize_board_type(board_type)
        return True
    except ValueError:
        return False


def get_all_config_keys() -> list[str]:
    """Get all valid canonical config keys.

    Returns:
        List of all config keys: ["hex8_2p", "hex8_3p", ..., "square19_4p"]
    """
    keys = []
    for bt in AI_BOARDS:
        for num_players in [2, 3, 4]:
            keys.append(make_config_key(bt, num_players))
    return sorted(keys)


# Canonical config keys for easy import
CANONICAL_CONFIG_KEYS = get_all_config_keys()


def normalize_database_filename(
    board_type: str | BoardType,
    num_players: int,
    prefix: str = "selfplay",
    suffix: str = "",
) -> str:
    """Generate a canonical database filename.

    Args:
        board_type: Board type string or enum.
        num_players: Number of players.
        prefix: Filename prefix (default: "selfplay").
        suffix: Optional suffix before .db extension.

    Returns:
        Canonical filename like "selfplay_square8_2p.db"

    Examples:
        >>> normalize_database_filename("sq8", 2)
        'selfplay_square8_2p.db'
        >>> normalize_database_filename("hex", 4, suffix="_vast123")
        'selfplay_hexagonal_4p_vast123.db'
    """
    if (
        not isinstance(prefix, str)
        or not prefix
        or prefix != prefix.strip()
        or "/" in prefix
        or "\\" in prefix
        or "\x00" in prefix
        or ".." in prefix
    ):
        raise ValueError(f"Invalid database filename prefix: {prefix!r}")
    if (
        not isinstance(suffix, str)
        or "/" in suffix
        or "\\" in suffix
        or "\x00" in suffix
        or ".." in suffix
    ):
        raise ValueError(f"Invalid database filename suffix: {suffix!r}")
    config_key = make_config_key(board_type, num_players)
    if suffix:
        return f"{prefix}_{config_key}{suffix}.db"
    return f"{prefix}_{config_key}.db"
