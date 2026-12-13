"""Extensible centerline glyphs in units of one body height.

The built-in paths use a ten-unit grid, with '/' separating pen strokes.
Each stroke starts with a point, then L, Q or C and absolute control points.
"""

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Glyph:
    strokes: tuple[np.ndarray, ...]
    advance: float
    joinable: bool = True


def _stroke(path):
    tokens = iter(re.findall(r"[LQC]|-?\d+(?:\.\d+)?", path))

    def point():
        return np.array([float(next(tokens)), float(next(tokens))]) / 10

    start = point()
    pieces = [start[None, :]]
    for op in tokens:
        controls = np.array([start] + [point() for _ in range({"L": 1, "Q": 2, "C": 3}[op])])
        length = np.linalg.norm(np.diff(controls, axis=0), axis=1).sum()
        n = max(1, int(np.ceil(length / 0.045)))
        t = np.linspace(0, 1, n + 1)[1:, None, None]
        # Vectorized de Casteljau evaluation for all three path primitives.
        curve = controls[None]
        for _ in range(len(controls) - 1):
            curve = (1 - t) * curve[:, :-1] + t * curve[:, 1:]
        pieces.append(curve[:, 0])
        start = controls[-1]
    return np.concatenate(pieces)


GLYPHS: dict[str, list[Glyph]] = {}


def register_glyph(char, path, *, advance=None, joinable=True):
    """Append a motor form for any Unicode codepoint."""
    if len(char) != 1:
        raise ValueError("expected one codepoint")
    strokes = tuple(_stroke(part) for part in path.split("/"))
    if advance is None:
        advance = max(s[:, 0].max() for s in strokes) + 0.06
    GLYPHS.setdefault(char, []).append(Glyph(strokes, float(advance), joinable))


_oval = "8 6 C8 12 0 12 0 5 C0 -2 8 -1 8 5"
_lower = {
    "a": _oval + " L8 10 L8 1 Q8 -1 10 1",
    "b": "1 15 L1 0 L1 6 C2 12 10 12 9 5 Q8 -2 1 1",
    "c": "8 8 C4 13 0 9 0 5 C0 0 4 -2 8 2",
    "d": _oval + " L8 15 L8 0",
    "e": "0 5 Q10 5 7 9 C4 12 0 9 0 5 C0 0 4 -2 8 2",
    "f": "7 14 Q2 18 2 10 L2 0 / 0 9 L6 9",
    "g": _oval + " L8 10 L8 -2 Q7 -8 1 -4",
    "h": "1 15 L1 0 L1 6 C2 11 8 12 8 6 L8 0",
    "i": "1 10 L1 0 / 1 13",
    "j": "4 10 L4 -2 Q4 -7 0 -4 / 4 13",
    "k": "1 15 L1 0 / 8 10 L1 4 L4 6 L9 0",
    "l": "2 15 L2 2 Q2 -1 4 1",
    "m": "0 10 L0 0 L0 6 C1 11 6 12 6 6 L6 0 L6 6 C7 11 12 12 12 6 L12 0",
    "n": "0 10 L0 0 L0 6 C2 12 8 11 8 6 L8 0",
    "o": _oval + " L8 6",
    "p": "0 10 L0 -5 L0 6 C1 12 9 11 8 5 Q7 -2 0 1",
    "q": _oval + " L8 10 L8 -5 L11 -3",
    "r": "0 10 L0 0 L0 6 Q2 11 6 9",
    "s": "7 9 C2 12 -2 7 3 5 C12 2 5 -2 0 1",
    "t": "3 14 L3 3 Q3 -2 7 1 / 0 10 L7 10",
    "u": "0 10 L0 3 C0 -2 8 -1 8 5 L8 10 L8 0",
    "v": "0 10 L4 0 L8 10",
    "w": "0 10 L3 0 L6 8 L9 0 L12 10",
    "x": "0 10 L8 0 / 8 10 L0 0",
    "y": "0 10 L4 0 / 8 10 L3 -3 Q2 -6 0 -5",
    "z": "0 10 L8 10 L0 0 L8 0",
}
_upper = {
    "A": "0 0 L5 15 L10 0 / 2 6 L8 6",
    "B": "0 0 L0 15 C12 16 12 8 2 8 L0 8 C14 9 13 -1 0 0",
    "C": "11 13 C-3 22 -3 -7 11 2",
    "D": "0 0 L0 15 C15 16 15 -1 0 0",
    "E": "9 15 L0 15 L0 0 L9 0 / 0 8 L7 8",
    "F": "9 15 L0 15 L0 0 / 0 8 L7 8",
    "G": "11 13 C-3 22 -3 -7 11 2 L11 7 L6 7",
    "H": "0 15 L0 0 / 10 15 L10 0 / 0 8 L10 8",
    "I": "0 15 L6 15 / 3 15 L3 0 / 0 0 L6 0",
    "J": "8 15 L8 5 Q8 -4 0 2",
    "K": "0 15 L0 0 / 10 15 L0 6 / 4 10 L11 0",
    "L": "0 15 L0 0 L9 0",
    "M": "0 0 L0 15 L6 5 L12 15 L12 0",
    "N": "0 0 L0 15 L10 0 L10 15",
    "O": "6 15 C-2 15 -2 0 6 0 C14 0 14 15 6 15",
    "P": "0 0 L0 15 C13 16 13 6 0 7",
    "Q": "6 15 C-2 15 -2 0 6 0 C14 0 14 15 6 15 / 7 4 L13 -2",
    "R": "0 0 L0 15 C13 16 13 6 0 7 / 4 7 L11 0",
    "S": "10 13 C2 20 -5 9 5 8 C16 6 9 -5 0 2",
    "T": "0 15 L12 15 / 6 15 L6 0",
    "U": "0 15 L0 5 C0 -2 10 -2 10 5 L10 15",
    "V": "0 15 L5 0 L10 15",
    "W": "0 15 L4 0 L8 11 L12 0 L16 15",
    "X": "0 15 L10 0 / 10 15 L0 0",
    "Y": "0 15 L5 8 L10 15 / 5 8 L5 0",
    "Z": "0 15 L10 15 L0 0 L10 0",
}
_symbols = {
    "0": "5 15 C-1 15 -1 0 5 0 C11 0 11 15 5 15",
    "1": "0 11 L4 15 L4 0",
    "2": "0 11 C1 18 12 16 8 9 L0 0 L10 0",
    "3": "0 13 C9 20 13 8 3 8 C14 9 9 -5 0 2",
    "4": "8 0 L8 15 L0 5 L11 5",
    "5": "9 15 L1 15 L0 8 C12 13 12 -4 0 1",
    "6": "8 15 Q0 14 0 5 C0 -2 9 -2 9 5 Q8 11 0 7",
    "7": "0 15 L10 15 L3 0",
    "8": "5 8 C-7 14 13 20 9 11 C7 8 0 7 0 4 C0 -3 11 -1 9 5 Q8 7 5 8",
    "9": "9 10 C9 17 0 17 0 10 C0 4 9 5 9 10 Q9 2 2 0",
    ".": "1 0",
    ",": "2 1 Q3 -1 0 -3",
    ":": "1 8 / 1 1",
    ";": "2 8 / 2 1 L0 -3",
    "!": "1 15 L1 4 / 1 0",
    "?": "0 12 C2 18 12 15 7 9 Q4 7 4 4 / 4 0",
    "-": "0 5 L6 5",
    "_": "0 -1 L9 -1",
    "+": "0 6 L10 6 / 5 11 L5 1",
    "=": "0 8 L9 8 / 0 4 L9 4",
    "*": "0 12 L8 8 / 0 8 L8 12 / 4 15 L4 5",
    "'": "2 15 L1 11",
    '"': "1 15 L0 11 / 5 15 L4 11",
    "`": "0 15 L2 12",
    "(": "4 16 Q-3 7 4 -2",
    ")": "0 16 Q7 7 0 -2",
    "[": "4 16 L0 16 L0 -2 L4 -2",
    "]": "0 16 L4 16 L4 -2 L0 -2",
    "{": "5 16 Q2 16 2 11 Q2 7 0 7 Q2 7 2 3 Q2 -2 5 -2",
    "}": "0 16 Q3 16 3 11 Q3 7 5 7 Q3 7 3 3 Q3 -2 0 -2",
    "/": "0 -2 L8 16",
    "\\": "0 16 L8 -2",
    "|": "1 16 L1 -2",
    "<": "8 12 L0 6 L8 0",
    ">": "0 12 L8 6 L0 0",
    "^": "0 10 L4 15 L8 10",
    "~": "0 6 C3 12 7 0 10 6",
    "$": _upper["S"] + " / 5 17 L5 -2",
    "#": "3 14 L1 0 / 9 14 L7 0 / 0 10 L11 10 / 0 4 L11 4",
    "%": "0 0 L10 15 / 2 15 C-1 15 -1 10 2 10 C5 10 5 15 2 15 / 8 5 C5 5 5 0 8 0 C11 0 11 5 8 5",
    "&": "12 0 C4 6 -1 14 5 15 C13 15 0 7 0 4 Q1 -6 12 7",
    "@": "10 7 C10 13 3 10 5 5 Q8 2 10 10 L10 5 C17 2 16 15 8 15 C-3 15 -3 -4 12 0",
}
_variants = {
    "a": "1 9 Q8 13 8 6 L8 0 L8 5 C-2 8 -2 -3 8 1",
    "e": "7 9 Q-1 12 3 6 C-5 2 3 -3 8 2",
    "g": _oval + " L8 10 L8 -2 C8 -9 -3 -4 6 -1 L11 1",
    "r": "0 0 L3 9 Q4 12 5 9 Q6 7 8 9",
    "s": "0 2 L5 10 C6 7 11 -2 1 0 Q4 1 9 1",
    "t": "0 1 Q9 15 5 14 L3 3 Q3 -2 8 1 / 0 8 L8 9",
    "y": "0 10 L0 3 C0 -2 8 0 8 5 L8 10 L8 -2 C8 -9 -3 -4 6 -1 L11 1",
    "7": "0 12 L0 15 L10 15 L3 0 / 2 7 L10 7",
}
for char, path in _lower.items():
    register_glyph(char, path)
for char, path in (_upper | _symbols).items():
    register_glyph(char, path, joinable=False)
for char, path in _variants.items():
    register_glyph(char, path, joinable=char in _lower)
