"""Make stdout UTF-8 safe.

Scheme text is full of rupee signs and Devanagari. On Windows the default
console codepage is cp1252, so printing a scheme name raises UnicodeEncodeError
and takes the whole script down. Every CLI entry point calls this first.
"""

from __future__ import annotations

import sys


def setup() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
