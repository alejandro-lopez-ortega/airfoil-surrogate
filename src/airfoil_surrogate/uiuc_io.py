"""Reading UIUC airfoil coordinate files.

This module does exactly one thing: turn a .dat file into numbers, and keep an
honest record of everything it had to ignore or work around along the way.

It deliberately makes NO judgement about whether an airfoil is valid, sane,
normalised, closed, single-element, or usable. That is the audit layer's job.
The rule here is: never raise on a malformed file, never silently discard a
line. Anything skipped shows up in `AirfoilFile.issues` with its line number.

Usage:
    from airfoil_surrogate.uiuc_io import load_dat

    af = load_dat("data/raw/uiuc/n0012.dat")
    af.name        -> "NACA 0012"
    af.xy          -> ndarray, shape (N, 2), float64
    af.n_points    -> N
    af.issues      -> list[Issue]

Run it directly for a quick look at one file:
    uv run python -m airfoil_surrogate.uiuc_io data/raw/uiuc/30p-30n.dat
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Some files use commas, some use runs of spaces, a few sneak in a tab despite
# the site's claim otherwise. Normalise all of it to plain whitespace.
_SEPARATORS = str.maketrans({",": " ", "\t": " "})


@dataclass(frozen=True)
class Issue:
    """One thing the loader ignored or had to work around.

    `line_no` is 1-based, counting every physical line in the file including
    blanks and comments, so it matches what your editor shows.
    """

    line_no: int
    kind: str  # "comment" | "blank" | "unparseable" | "wrong_field_count" | "encoding" | "numeric_first_line"
    text: str


@dataclass
class AirfoilFile:
    """A .dat file, read.

    Attributes
    ----------
    path
        Where it came from.
    name
        Contents of the first line, stripped -- or None if the first line
        parsed as numbers (see `first_line_numeric`).
    xy
        Coordinates, shape (N, 2), in file order. May be empty. No
        normalisation, reordering, or de-duplication has been applied.
    issues
        Everything skipped or worked around, in line order.
    first_line_numeric
        True when line 1 parsed as two numbers rather than a name. This is
        ambiguous by nature: it may be a Lednicer-style point-count header
        (e.g. "61. 61."), or a genuine coordinate in a file whose name line is
        missing. The loader does not guess -- the values ARE included in `xy`,
        and it is left to the audit layer to decide. Files hitting this will
        usually announce themselves as an x-range anomaly.
    encoding
        Which codec actually decoded the file ("utf-8" or "latin-1"). A few
        European airfoil names (Göttingen, Wortmann) carry non-ASCII bytes.
    had_crlf
        True if the raw bytes contained CRLF line endings. Informational; the
        loader handles them regardless.
    """

    path: Path
    name: str | None
    xy: np.ndarray
    issues: list[Issue] = field(default_factory=list)
    first_line_numeric: bool = False
    encoding: str = "utf-8"
    had_crlf: bool = False

    @property
    def n_points(self) -> int:
        return int(self.xy.shape[0])

    @property
    def n_comment_lines(self) -> int:
        return sum(1 for i in self.issues if i.kind == "comment")

    @property
    def n_unparseable(self) -> int:
        return sum(
            1 for i in self.issues if i.kind in ("unparseable", "wrong_field_count")
        )

    def summary(self) -> str:
        bits = [
            f"{self.path.name}",
            f"name={self.name!r}",
            f"n_points={self.n_points}",
        ]
        if self.n_points:
            x, y = self.xy[:, 0], self.xy[:, 1]
            bits.append(f"x=[{x.min():.4f}, {x.max():.4f}]")
            bits.append(f"y=[{y.min():.4f}, {y.max():.4f}]")
        if self.n_comment_lines:
            bits.append(f"comments={self.n_comment_lines}")
        if self.n_unparseable:
            bits.append(f"unparseable={self.n_unparseable}")
        if self.first_line_numeric:
            bits.append("FIRST_LINE_NUMERIC")
        if self.encoding != "utf-8":
            bits.append(f"encoding={self.encoding}")
        return "  ".join(bits)


def _read_text(path: Path) -> tuple[str, str, bool]:
    """Return (text, encoding_used, had_crlf).

    Read as bytes first so the CRLF check is on what's actually on disk, then
    decode with a fallback. Python's universal newlines would otherwise hide
    the CRLF from us -- which is fine for parsing, but we want to report it.
    """
    raw = path.read_bytes()
    had_crlf = b"\r\n" in raw
    for encoding in ("utf-8", "latin-1"):
        try:
            return raw.decode(encoding), encoding, had_crlf
        except UnicodeDecodeError:
            continue
    # latin-1 maps every byte, so this is unreachable in practice.
    return raw.decode("utf-8", errors="replace"), "utf-8-replace", had_crlf


def _parse_pair(line: str) -> tuple[float, float] | None:
    """Parse a coordinate line, or return None if it isn't one.

    Returns None rather than raising: the caller records it as an issue and
    keeps going. A file with one bad line in the middle is still worth reading.
    """
    fields = line.translate(_SEPARATORS).split()
    if len(fields) != 2:
        return None
    try:
        return float(fields[0]), float(fields[1])
    except ValueError:
        return None


def load_dat(path: str | Path) -> AirfoilFile:
    """Read one UIUC .dat file.

    Handles, without complaint: CRLF endings, blank lines anywhere, '#'
    comment lines anywhere (the UIUC site confirms these can appear at any
    point in a file, not just the top), comma or tab separators, trailing
    whitespace, and non-UTF-8 names.

    Does NOT handle, on purpose: anything requiring a decision about what the
    data means. Multi-element files, reversed point order, unclosed contours,
    unnormalised chords and duplicate points all load without error and are
    left for you to detect.
    """
    path = Path(path)
    text, encoding, had_crlf = _read_text(path)

    issues: list[Issue] = []
    points: list[tuple[float, float]] = []
    name: str | None = None
    first_line_numeric = False
    name_taken = False

    # splitlines() handles \r\n, \n and bare \r alike.
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()

        if not line:
            issues.append(Issue(line_no, "blank", ""))
            continue

        if line.startswith("#"):
            issues.append(Issue(line_no, "comment", line))
            continue

        pair = _parse_pair(line)

        # The first non-blank, non-comment line is the name -- unless it parses
        # as two numbers, in which case this file has no name line and we keep
        # the numbers.
        if not name_taken:
            name_taken = True
            if pair is None:
                name = line
                continue
            first_line_numeric = True
            issues.append(Issue(line_no, "numeric_first_line", line))
            points.append(pair)
            continue

        if pair is None:
            kind = (
                "wrong_field_count"
                if len(line.translate(_SEPARATORS).split()) != 2
                else "unparseable"
            )
            issues.append(Issue(line_no, kind, line))
            continue

        points.append(pair)

    xy = (
        np.asarray(points, dtype=np.float64)
        if points
        else np.empty((0, 2), dtype=np.float64)
    )

    return AirfoilFile(
        path=path,
        name=name,
        xy=xy,
        issues=issues,
        first_line_numeric=first_line_numeric,
        encoding=encoding,
        had_crlf=had_crlf,
    )


def iter_dat_files(directory: str | Path) -> list[Path]:
    """Every .dat file in `directory`, sorted. Non-recursive by design --
    if your data directory has grown subdirectories, you want to know."""
    return sorted(Path(directory).glob("*.dat"))


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)

    for arg in sys.argv[1:]:
        af = load_dat(arg)
        print(af.summary())
        for issue in af.issues:
            if issue.kind != "blank":
                print(f"    line {issue.line_no:>5}  {issue.kind:<20} {issue.text[:60]}")
