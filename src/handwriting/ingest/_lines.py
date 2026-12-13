"""Common line assembly from sequences of [x, y-down, half-width]."""

from dataclasses import asdict

import numpy as np

from ..schema import CanonicalStrokeSample, canonicalize_points
from .appearance import AppearanceProfile


def median_rgb(colors):
    return tuple(map(int, np.rint(np.median(colors, axis=0))))


def _line_groups(strokes):
    intervals = np.array([(s[:, 1].min(), s[:, 1].max()) for s in strokes])
    heights = intervals[:, 1] - intervals[:, 0]
    nib = np.median([np.median(s[:, 2]) * 2 for s in strokes])
    body = max(4 * nib, np.percentile(heights, 75))
    # First cluster substantial strokes. Attach detached marks to the closest
    # body afterwards, so a row of dots cannot bridge two adjacent lines.
    groups = []
    for i in np.argsort(intervals[:, 0], kind="stable"):
        lo, hi = intervals[i]
        if heights[i] < 0.25 * body:
            continue
        if groups and lo <= groups[-1][1] + 0.08 * body:
            groups[-1][1] = max(groups[-1][1], hi)
            groups[-1][2].append(i)
        else:
            groups.append([lo, hi, [i]])
    for i in np.flatnonzero(heights < 0.25 * body):
        lo, hi = intervals[i]
        distances = [max(a - hi, lo - b, 0) for a, b, _ in groups]
        if distances and min(distances) <= 0.45 * body:
            groups[np.argmin(distances)][2].append(i)
        else:
            groups.append([lo, hi, [i]])
    for _, _, indices in sorted(groups, key=lambda group: group[0]):
        yield sorted(indices, key=lambda i: (strokes[i][:, 0].min(), i))


def assemble_lines(strokes, colors, background, name, source, page=None):
    lines = []
    if not strokes:
        return lines
    for index, ids in enumerate(_line_groups(strokes)):
        raw = np.concatenate([strokes[i] for i in ids])
        lifts = np.zeros(len(raw))
        lifts[np.cumsum([len(strokes[i]) for i in ids]) - 1] = 1
        points, meta = canonicalize_points(raw[:, :2], lifts, raw[:, 2])
        widths = 2 * points[:, 2]
        nib = float(np.median(widths))
        low, high = np.percentile(widths, [10, 90])
        profile = AppearanceProfile(
            nib,
            float(np.clip((high - low) / max(2 * nib, 1e-8), 0, 1)),
            median_rgb([colors[i] for i in ids]),
            background,
        )
        meta.update(
            page_index=page,
            line_index=index,
            appearance=asdict(profile),
            nib_width_px=float(2 * np.median(raw[:, 2])),
        )
        prefix = name if page is None else f"{name}:p{page}"
        lines.append(
            CanonicalStrokeSample(name, f"{prefix}:l{index}", "", points, source=source, meta=meta)
        )
    return lines


def summarize(lines):
    if not lines:
        return AppearanceProfile()
    profiles = [s.meta["appearance"] for s in lines]
    return AppearanceProfile(
        float(np.median([p["nib_width_rel"] for p in profiles])),
        float(np.median([p["pressure_gain"] for p in profiles])),
        median_rgb([p["ink_rgb"] for p in profiles]),
        median_rgb([p["bg_rgb"] for p in profiles]),
    )
