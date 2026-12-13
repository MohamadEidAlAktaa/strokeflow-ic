"""Canonical tangent-constrained cubic chains.

Every stroke begins with a move relative to the previous endpoint (initially
the origin). Its angle seeds the stroke's first tangent. Each draw inherits
the last angle as its start tangent and stores its own end angle. This also
represents isolated dots and consecutive strokes at the same coordinates.
"""

import numpy as np

from ..schema import stroke_slices
from .r1_arclength import geometry


def _evaluate(control, t):
    u = 1 - t
    return (
        u**3 * control[0]
        + 3 * u**2 * t * control[1]
        + 3 * u * t**2 * control[2]
        + t**3 * control[3]
    )


def _fit(xy, arc, start, end, eps):
    """Nonnegative least squares for two handle lengths at fixed chord times."""
    chord = xy[-1] - xy[0]
    length = arc[-1] - arc[0]
    if len(xy) == 2:
        # Bound the handle offsets from the chord even at sharp reversals.
        errors = np.linalg.norm(np.array([start, end]) - chord / length, axis=1)
        handles = np.minimum(length / 3, eps / np.maximum(errors, 1e-12))
        return handles[0], handles[1], None

    t = ((arc - arc[0]) / length)[:, None]
    u = 1 - t
    a, b = 3 * u**2 * t * start, -3 * u * t**2 * end
    base = xy[0] + (t**2 * (3 - 2 * t)) * chord
    residual = xy - base
    aa, ab, bb = (a * a).sum(), (a * b).sum(), (b * b).sum()
    ar, br = (a * residual).sum(), (b * residual).sum()
    det = aa * bb - ab**2
    if det > 1e-10 * aa * bb:
        alpha = (bb * ar - ab * br) / det
        beta = (aa * br - ab * ar) / det
    else:
        alpha = beta = length / 3
    # Keep endpoint derivatives nonzero so adjacent unit tangents agree.
    minimum = min(1e-5 * length, eps / 4)
    if alpha < minimum:
        alpha, beta = minimum, (br - ab * minimum) / bb
    if beta < minimum:
        beta, alpha = minimum, max(minimum, (ar - ab * minimum) / aa)
    control = np.array([xy[0], xy[0] + alpha * start, xy[-1] - beta * end, xy[-1]])
    fit = _evaluate(control, t)
    derivative = (
        u**2 * (control[1] - control[0])
        + 2 * u * t * (control[2] - control[1])
        + t**2 * (control[3] - control[2])
    )
    # The difference between the cubic and each input chord is itself a
    # cubic. Its Bernstein control hull bounds the error between vertices.
    offset = fit - xy
    dt = np.diff(t, axis=0)
    third = np.diff(xy, axis=0) / 3
    errors = np.stack(
        [
            offset[:-1],
            offset[:-1] + dt * derivative[:-1] - third,
            offset[1:] - dt * derivative[1:] + third,
            offset[1:],
        ]
    )
    squared = (errors**2).sum(axis=2)
    if squared.max() <= eps**2:
        return alpha, beta, None
    side, i = np.unravel_index(squared.argmax(), squared.shape)
    return alpha, beta, min(len(xy) - 2, max(1, i + int(side >= 2)))


def _stroke_tokens(xy, cursor, eps, corner_angle):
    jump = xy[0] - cursor
    if len(xy) == 1:
        yield (*jump, 0.0, 0.0, 0.0, 1), 0, 0
        return
    diff = np.diff(xy, axis=0)
    lengths = np.linalg.norm(diff, axis=1)
    arc = np.r_[0.0, lengths.cumsum()]
    direction = diff / lengths[:, None]
    # Interior tangents bisect the incoming and outgoing unit chords.
    mid = direction[:-1] + direction[1:]
    cusps = np.linalg.norm(mid, axis=1) < 1e-8
    mid[cusps] = direction[1:][cusps]
    tangents = np.vstack([direction[0], mid, direction[-1]])
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    angles = np.arctan2(tangents[:, 1], tangents[:, 0])
    yield (*jump, 0.0, 0.0, angles[0], 1), 0, 0
    dots = (direction[:-1] * direction[1:]).sum(axis=1)
    corners = np.flatnonzero(dots <= np.cos(np.deg2rad(corner_angle))) + 1
    boundaries = np.r_[0, corners, len(xy) - 1]
    # Depth-first subdivision without a Python recursion limit for long strokes.
    stack = list(zip(boundaries[:-1], boundaries[1:]))[::-1]
    while stack:
        i, j = stack.pop()
        span = slice(i, j + 1)
        a, b, split = _fit(xy[span], arc[span], tangents[i], tangents[j], eps)
        if split is None:
            yield (*(xy[j] - xy[i]), a, b, angles[j], 0), i, j
        else:
            stack.extend([(i + split, j), (i, i + split)])


def encode_r2(sample, eps=0.02, corner_angle=50):
    """Encode geometry as [dx3, dy3, alpha, beta, theta_out (radians), move]."""
    return _encode(sample, eps, corner_angle, None)[0]


def encode_r2_with_chars(sample, eps=0.02, corner_angle=50):
    """Return tokens and source text indices, including -1 for unaligned spans."""
    return _encode(sample, eps, corner_angle, getattr(sample, "char_ids", None))


def _encode(sample, eps, corner_angle, ids):
    if not np.isfinite(eps) or eps <= 0 or not 0 < corner_angle <= 180:
        raise ValueError("invalid fitting tolerance or corner angle")
    points = geometry(sample)
    tokens, labels = [], []
    cursor = np.zeros(2)
    for span in stroke_slices(points[:, 2]):
        xy = points[span, :2]
        keep = np.flatnonzero(np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)])
        for token, i, j in _stroke_tokens(xy[keep], cursor, eps, corner_angle):
            tokens.append(token)
            if ids is None:
                labels.append(-1)
            elif i == j:
                labels.append(ids[span.start])
            else:
                # Vote in the original span, including repeated points.
                stop = len(xy) if j == len(keep) - 1 else keep[j] + 1
                votes = ids[span][keep[i] : stop]
                counts = np.bincount(votes + 1)
                winner = counts.argmax()
                labels.append(
                    winner - 1 if counts[winner] * 2 > len(votes) else votes[(len(votes) - 1) // 2]
                )
        cursor = xy[-1]
    return np.asarray(tokens, dtype=np.float32).reshape(-1, 6), np.asarray(labels, dtype=np.int32)


def _matrix(values, width):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != width or not np.isfinite(values).all():
        raise ValueError(f"expected finite (T, {width}) tokens")
    return values


def r2_to_continuous(tokens):
    """Use a unit vector to interpolate directions across the angle branch cut."""
    x = _matrix(tokens, 6)
    return np.column_stack((x[:, :4], np.cos(x[:, 4]), np.sin(x[:, 4]), x[:, 5]))


def continuous_to_r2(arr, move_thresh=0.5):
    """Project flow samples back onto the decoder's domain, using angle 0 at (0,0)."""
    x = _matrix(arr, 7)
    angle = np.arctan2(x[:, 5], x[:, 4])
    angle[(x[:, 4:6] == 0).all(1)] = 0
    moves = x[:, 6] > move_thresh
    if len(moves):
        moves[0] = True
    return np.column_stack((x[:, :2], x[:, 2:4].clip(min=0), angle, moves))


def decode_r2(tokens, samples_per_seg=8):
    """Emit one point per move and samples_per_seg points per cubic (including end)."""
    tokens = np.asarray(tokens, dtype=float)
    if (
        not isinstance(samples_per_seg, (int, np.integer))
        or samples_per_seg < 1
        or tokens.ndim != 2
        or tokens.shape[1] != 6
        or not np.isfinite(tokens).all()
    ):
        raise ValueError("expected (N, 6) tokens and a positive sampling count")
    if not len(tokens):
        return np.empty((0, 3))
    moves = tokens[:, 5] > 0.5
    if not moves[0]:
        raise ValueError("the first token must be a move")
    ends = tokens[:, :2].cumsum(axis=0)
    directions = np.column_stack([np.cos(tokens[:, 4]), np.sin(tokens[:, 4])])
    points = []
    t = np.linspace(0, 1, samples_per_seg + 1)[1:, None]
    for i, move in enumerate(moves):
        if move:
            if points:
                points[-1][-1, 2] = 1
            points.append(np.array([[*ends[i], 0.0]]))
        else:
            control = [
                ends[i - 1],
                ends[i - 1] + tokens[i, 2] * directions[i - 1],
                ends[i] - tokens[i, 3] * directions[i],
                ends[i],
            ]
            points.append(np.column_stack([_evaluate(control, t), np.zeros(len(t))]))
    points[-1][-1, 2] = 1
    return np.concatenate(points)
