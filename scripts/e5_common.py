"""Small helpers shared by the E5 scripts."""

from __future__ import annotations

from pathlib import Path


def replace_marked(path: Path, tables: dict[str, str], prefix: str = "e5:tables") -> None:
    """Replace the text between ``<!-- {prefix}:{key}:start -->`` and ``...:end -->`` for every key."""
    text = path.read_text()
    for key, body in tables.items():
        start, end = f"<!-- {prefix}:{key}:start -->", f"<!-- {prefix}:{key}:end -->"
        if start not in text or end not in text:
            raise SystemExit(f"{path}: missing marker {start}")
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        text = f"{head}{start}\n{body}\n{end}{tail}"
    path.write_text(text)
