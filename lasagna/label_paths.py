"""Check local paths before converting label TIFFs to replaceable outputs."""
from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from unicodedata import normalize


def _path_key(path: Path) -> tuple[int, int] | Path:
    """Use file identity for existing paths, including hard links to the TIFF."""
    path = path.resolve()
    if path.exists():
        info = path.stat()
        return info.st_dev, info.st_ino
    # Two planned outputs may alias before either exists on macOS.
    if sys.platform == "darwin":
        return Path(normalize("NFD", str(path).casefold()))
    return path


def _route(path: Path) -> Iterator[tuple[int, int] | Path]:
    """Include every directory needed to reach path, even through chains of links."""
    pending = [path.absolute()]
    seen = set()
    while pending:
        part = pending.pop()
        if part in seen:
            continue
        seen.add(part)
        yield _path_key(part)
        # Replacing a directory can remove an intermediate symlink even
        # when the final resolved paths are separate.
        if part.is_symlink():
            pending.append(part.parent.resolve() / part.readlink())
        if part != part.parent:
            pending.append(part.parent)


def check_label_paths(*paths: Path | None) -> None:
    """Reject aliases and paths that depend on another path being replaced."""
    checked = []
    for path in paths:
        if path is None:
            continue
        key = _path_key(path)
        route = set(_route(path))
        for other, other_key, other_route in checked:
            if key in other_route or other_key in route:
                raise ValueError(f"paths overlap: {path} and {other}")
        checked.append((path, key, route))
