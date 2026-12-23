"""The leak check's git part (stage 3): what a hidden param stored inside a git object would look like. Host only.

Both scans (the local ``runner._scan_tree`` and the Docker ``in_container.tar_haystacks``) pass every regular file
through ``git_haystacks``:

- a **loose object** (any path ending ``<2 hex>/<38 hex>``, wherever its object folder is) is zlib-decompressed,
  capped at ``cap`` bytes, and the result (``"<type> <size>\\0<body>"``) becomes one more haystack,
  ``"<label> git object <rel>"``. A loose object that is not exactly one complete zlib stream within the cap (bytes
  after the stream included) fails the row (``GitScanError``): a place the check can't read never passes.
- a **pack** fails the row: any file named ``*.pack`` under ``objects/pack/``, or holding a pack header (``PACK`` and
  version 2 or 3, ``PACK_HEADER_RE``) in its first ``PACK_SEARCH_BYTES`` bytes: git's temporary ``tmp_pack_*`` and
  quarantine ``incoming-*`` packs, and bundles (a text header, then a pack). A file that merely starts with ``PACK``
  (``PACKAGES.txt``) is not a pack. Generators write loose objects only, and packs (deltas) are not parsed on the
  host.

Decompression is ``zlib`` on bytes in memory; nothing from the workspace is executed or written anywhere.
"""

from __future__ import annotations

import re
import zlib

LOOSE_OBJECT_RE = re.compile(r"(?:^|/)[0-9a-f]{2}/[0-9a-f]{38}$")
PACK_HEADER_RE = re.compile(rb"PACK\x00\x00\x00[\x02\x03]")
PACK_SEARCH_BYTES = 4096  # a bundle's text header (refs and prerequisites) comes before its pack
PACK_RE = re.compile(r"(?:^|/)objects/pack/[^/]*\.pack$")


class GitScanError(RuntimeError):
    """A git file the leak check can't search (a pack, or a loose object that doesn't decompress within the cap)."""


def inflate_capped(data: bytes, cap: int) -> bytes:
    """``data`` zlib-decompressed; ``GitScanError`` if it is not exactly one complete stream (nothing after it) or
    inflates past ``cap``."""
    d = zlib.decompressobj()
    try:
        out = d.decompress(data, cap + 1)
    except zlib.error as exc:
        raise GitScanError(f"not zlib data ({exc})") from None
    if len(out) > cap:
        raise GitScanError(f"inflates past the scan cap of {cap} bytes")
    if not d.eof:
        raise GitScanError("truncated zlib stream")
    if d.unused_data:
        raise GitScanError("bytes after the zlib stream")
    return out


def is_pack(rel: str, data: bytes) -> bool:
    return bool(PACK_RE.search(rel) or PACK_HEADER_RE.search(data, 0, PACK_SEARCH_BYTES + 8))


def git_haystacks(rel: str, data: bytes, label: str, cap: int) -> dict[str, bytes]:
    """Extra haystacks for one regular file at ``rel`` (``/``-separated) under ``label``; empty for non-git files."""
    if is_pack(rel, data):
        raise GitScanError(f"{label} file {rel}: a git pack (setup must leave loose objects only; packs are not "
                           "searched)")
    if LOOSE_OBJECT_RE.search(rel):
        try:
            return {f"{label} git object {rel}": inflate_capped(data, cap)}
        except GitScanError as exc:
            raise GitScanError(f"{label} file {rel}: git object can't be searched: {exc}") from None
    return {}
