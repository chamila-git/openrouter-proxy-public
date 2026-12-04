"""Allowlisted fixture-read tool for the soak test tool-call loop.

Only allows reading files inside tests/fixtures/ relative to this repository.
Rejects path traversal, absolute paths, and any file outside the fixtures directory.
"""
from __future__ import annotations

from pathlib import Path

# The canonical fixtures directory (absolute, resolved).
_FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


class FixtureToolError(Exception):
    pass


def read_fixture_file(path: str) -> str:
    """Read and return the contents of a file inside tests/fixtures/.

    Parameters
    ----------
    path:
        Relative path within tests/fixtures/ (e.g., "sample.txt").
        Must not be absolute and must not escape the fixtures directory.

    Returns
    -------
    str
        File contents as a UTF-8 string.

    Raises
    ------
    FixtureToolError
        On any path traversal attempt, absolute path, missing file, or other
        disallowed access.
    """
    if not isinstance(path, str):
        raise FixtureToolError(f"path must be a string, got {type(path)}")

    # Reject obvious traversal markers.
    if ".." in path:
        raise FixtureToolError(f"path traversal rejected: {path!r}")

    # Build and resolve the candidate path.
    candidate = (_FIXTURES_DIR / path).resolve()

    # Ensure the resolved path is inside the fixtures directory.
    try:
        candidate.relative_to(_FIXTURES_DIR)
    except ValueError:
        raise FixtureToolError(f"access outside fixtures directory rejected: {path!r}")

    if not candidate.exists():
        raise FixtureToolError(f"fixture file not found: {path!r}")
    if not candidate.is_file():
        raise FixtureToolError(f"path is not a file: {path!r}")

    return candidate.read_text(encoding="utf-8")


def execute_tool_call(tool_name: str, arguments: dict) -> str:
    """Dispatch an allowlisted tool call from a model response.

    Only ``read_fixture_file`` is permitted.
    All other tool names are rejected.
    """
    if tool_name == "read_fixture_file":
        path = arguments.get("path", "")
        return read_fixture_file(path)
    raise FixtureToolError(
        f"tool {tool_name!r} is not in the allowlist. "
        "Only read_fixture_file is permitted."
    )
