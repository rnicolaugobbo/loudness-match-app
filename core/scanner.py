"""Fast iterative filesystem scanner and Source <-> Deliverable matcher.

Designed for 100,000+ audio files per project:
- Uses os.scandir stack traversal (no recursion limit, minimal syscalls).
- Ignores macOS metadata files (.DS_Store, ._* AppleDouble forks).
- Matches first by relative path (preserves nested localization folder structures),
  then falls back to unique filename matching.
- Explicitly flags duplicate filenames rather than silently mismatching.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from dsp.audio_io import SUPPORTED_AUDIO_EXTENSIONS

from .models import MatchedItem, ScannedFile


def _scan_tree(root_dir: str) -> List[ScannedFile]:
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root_dir}")

    results: List[ScannedFile] = []
    stack: List[Path] = [root]

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name.startswith("._"):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        ext = os.path.splitext(name)[1].lower()
                        if ext in SUPPORTED_AUDIO_EXTENSIONS:
                            try:
                                size_bytes = entry.stat(follow_symlinks=False).st_size
                            except OSError:
                                size_bytes = 0
                            abs_path = entry.path
                            rel_path = os.path.relpath(abs_path, root)
                            results.append(
                                ScannedFile(
                                    abs_path=abs_path,
                                    rel_path=rel_path,
                                    filename=name,
                                    size_bytes=size_bytes,
                                )
                            )
        except PermissionError:
            continue

    results.sort(key=lambda f: f.rel_path)
    return results


def scan_and_match(
    source_dir: str,
    deliverables_dir: str,
    output_dir: str,
) -> Tuple[List[MatchedItem], Dict[str, int]]:
    """Scan source and deliverable folders and pair files by rel_path then filename."""
    sources = _scan_tree(source_dir)
    deliverables = _scan_tree(deliverables_dir)
    out_root = Path(output_dir).resolve()

    src_by_rel: Dict[str, ScannedFile] = {s.rel_path: s for s in sources}
    src_by_name: Dict[str, List[ScannedFile]] = defaultdict(list)
    for s in sources:
        src_by_name[s.filename].append(s)

    deliv_by_name: Dict[str, List[ScannedFile]] = defaultdict(list)
    for d in deliverables:
        deliv_by_name[d.filename].append(d)

    items: List[MatchedItem] = []
    matched_source_paths = set()

    counts = {
        "total_source_files": len(sources),
        "total_deliverable_files": len(deliverables),
        "matched_pairs": 0,
        "unmatched_deliverables": 0,
        "unmatched_sources": 0,
        "duplicate_conflicts": 0,
    }

    for d in deliverables:
        out_path = str(out_root / d.rel_path)

        # 1. Exact relative path match
        if d.rel_path in src_by_rel:
            s = src_by_rel[d.rel_path]
            matched_source_paths.add(s.abs_path)
            counts["matched_pairs"] += 1
            items.append(
                MatchedItem(
                    filename=d.filename,
                    rel_path=d.rel_path,
                    source_path=s.abs_path,
                    deliverable_path=d.abs_path,
                    output_path=out_path,
                    status="pending",
                )
            )
            continue

        # 2. Unique filename match
        candidates = src_by_name.get(d.filename, [])
        if len(candidates) == 1 and len(deliv_by_name[d.filename]) == 1:
            s = candidates[0]
            matched_source_paths.add(s.abs_path)
            counts["matched_pairs"] += 1
            items.append(
                MatchedItem(
                    filename=d.filename,
                    rel_path=d.rel_path,
                    source_path=s.abs_path,
                    deliverable_path=d.abs_path,
                    output_path=out_path,
                    status="pending",
                )
            )
        elif len(candidates) > 1 or (len(candidates) == 1 and len(deliv_by_name[d.filename]) > 1):
            counts["duplicate_conflicts"] += 1
            items.append(
                MatchedItem(
                    filename=d.filename,
                    rel_path=d.rel_path,
                    source_path=candidates[0].abs_path if candidates else None,
                    deliverable_path=d.abs_path,
                    output_path=out_path,
                    status="duplicate_ambiguous",
                )
            )
        else:
            counts["unmatched_deliverables"] += 1
            items.append(
                MatchedItem(
                    filename=d.filename,
                    rel_path=d.rel_path,
                    source_path=None,
                    deliverable_path=d.abs_path,
                    output_path=out_path,
                    status="unmatched_deliverable",
                )
            )

    for s in sources:
        if s.abs_path not in matched_source_paths:
            counts["unmatched_sources"] += 1
            items.append(
                MatchedItem(
                    filename=s.filename,
                    rel_path=s.rel_path,
                    source_path=s.abs_path,
                    deliverable_path=None,
                    output_path=None,
                    status="unmatched_source",
                )
            )

    return items, counts
