"""Read Git unified diffs or one bare patch. Paths use Git's UTF-8 quoting.

Only the preamble can name files. Once inside a hunk, every leading plus
or minus counts as a change, regardless of the following characters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIFF_GIT_RE = re.compile(r'^diff --git ("a/.*"|a/.*?) ("b/.*"|b/.*)$')


def _path(token: str, prefix: str = "") -> str:
    """Git C-quotes individual bytes, including octal escapes for UTF-8."""
    if token.startswith('"') and token.endswith('"'):
        escapes = {ord(k): v for k, v in zip('abtnvfr"\\', b'\a\b\t\n\v\f\r"\\')}

        def decode(match):
            value = match[1]
            return bytes([int(value, 8) if len(value) == 3 else escapes[value[0]]])

        raw = re.sub(rb'\\([0-3][0-7]{2}|[abtnvfr"\\])', decode, token[1:-1].encode())
        token = raw.decode("utf-8", errors="replace")
    return token.removeprefix(prefix)


@dataclass(frozen=True)
class ParsedFile:
    """One changed file, in the same shape `files_changed.parquet` rows have
    (`filename`, `status`, `patch`), plus `additions`/`deletions` counted
    directly from the hunk body (GitHub supplies these as separate columns;
    a raw diff does not, so they are derived here instead of trusted from
    the caller)."""

    filename: str
    status: str
    patch: str  # hunk-only body, "" if no textual hunks (e.g. pure rename, binary)
    additions: int
    deletions: int


def _parse_block(block_lines: list[str]) -> ParsedFile | None:
    status = "modified"
    old_name = new_name = ""
    body = []
    for i, line in enumerate(block_lines):
        if line.startswith("@@"):
            body = block_lines[i:]
            break
        if match := _DIFF_GIT_RE.match(line):
            old_name, new_name = _path(match[1], "a/"), _path(match[2], "b/")
        elif line.startswith("new file mode"):
            status = "added"
        elif line.startswith("deleted file mode"):
            status = "removed"
        elif line.startswith("rename from "):
            status = "renamed"
            old_name = _path(line[len("rename from "):])
        elif line.startswith("rename to "):
            status = "renamed"
            new_name = _path(line[len("rename to "):])
        elif line.startswith(("--- ", "+++ ")):
            token = line[4:].split("\t", 1)[0]
            if line.startswith("--- "):
                old_name = "" if token == "/dev/null" else _path(token, "a/")
                if token == "/dev/null":
                    status = "added"
            else:
                new_name = "" if token == "/dev/null" else _path(token, "b/")
                if token == "/dev/null":
                    status = "removed"

    if not (new_name or old_name):
        return None
    if not new_name and status == "modified":
        status = "removed"
    return ParsedFile(
        filename=new_name or old_name, status=status, patch="\n".join(body),
        additions=sum(line.startswith("+") for line in body),
        deletions=sum(line.startswith("-") for line in body),
    )


def parse_unified_diff(diff_text: str) -> list[ParsedFile]:
    """Split `diff_text` into per-file blocks and parse each one. Returns an
    empty list for empty/whitespace-only input or a diff with no
    identifiable file blocks."""
    if not diff_text or not diff_text.strip():
        return []

    lines = diff_text.removesuffix("\n").replace("\r\n", "\n").split("\n")
    boundaries = [i for i, line in enumerate(lines) if line.startswith("diff --git ")]
    if not boundaries:
        blocks = [(0, len(lines))]
    else:
        boundaries.append(len(lines))
        blocks = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]

    files: list[ParsedFile] = []
    for start, end in blocks:
        parsed = _parse_block(lines[start:end])
        if parsed is not None:
            files.append(parsed)
    return files
