"""Deterministic supersampled ink, scalable vector output and visual audits."""

from pathlib import Path

import numpy as np
import svgwrite
from PIL import Image, ImageDraw, ImageFont

from ..ingest.appearance import AppearanceProfile
from ..repr.r1_arclength import geometry
from ..schema import stroke_slices


def _layout(points, height, pad):
    if pad < 0 or height <= 2 * pad:
        raise ValueError("height must exceed twice the nonnegative padding")
    p = geometry(points)
    xy = p[:, :2] * [1, -1]
    if not len(p):
        return [], height, 1
    xy -= xy.min(0)
    w, h = xy.max(0)
    scale = (height - 2 * pad) / max(h, 0.25)
    width = int(np.ceil(w * scale)) + 2 * pad + 1
    xy = xy * scale + [pad, (height - h * scale) / 2]
    return [xy[s] for s in stroke_slices(p[:, 2])], width, scale


def _diameters(path, profile, scale):
    base = profile.nib_width_rel * scale
    if len(path) < 2:
        return np.array([base])
    tangent = np.gradient(path, axis=0)
    speed = np.linalg.norm(tangent, axis=1)
    unit = tangent / np.maximum(speed[:, None], 1e-6)
    bend = np.linalg.norm(np.gradient(unit, axis=0), axis=1)
    slow = 1 - speed / max(speed.mean(), 1e-6)
    arc = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    taper = np.exp(-np.minimum(arc, arc[-1] - arc) / max(2 * base, 1e-6))
    pressure = 0.45 * slow + 0.5 * bend - 0.65 * taper
    return base * np.clip(1 + profile.pressure_gain * pressure, 0.3, 2)


def _render(points, height, pad, line_width, appearance):
    paths, width, scale = _layout(points, height, pad)
    profile = appearance or AppearanceProfile()
    factor = 4
    image = Image.new(
        "RGB" if appearance else "L",
        (width * factor, height * factor),
        profile.bg_rgb if appearance else 255,
    )
    draw = ImageDraw.Draw(image)
    ink = profile.ink_rgb if appearance else 0
    for path in paths:
        d = _diameters(path, appearance, scale) if appearance else np.full(len(path), line_width)
        coords = (path + 0.5) * factor - 0.5
        for i, ((x, y), diameter) in enumerate(zip(coords, d * factor)):
            r = max(0, diameter - 1) / 2
            draw.ellipse((x - r, y - r, x + r, y + r), fill=ink)
            if i:
                draw.line(
                    [tuple(coords[i - 1]), (x, y)],
                    fill=ink,
                    width=max(1, round((diameter + d[i - 1] * factor) / 2)),
                )
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))


def render_neutral(points, height=64, line_width=1.5, pad=8):
    """uint8 grayscale, independent of width channel, color and texture."""
    return _render(points, height, pad, line_width, None)


def render_appearance(points, appearance: AppearanceProfile, height=96, pad=12):
    """uint8 RGB physical pen. Point spacing serves as a speed proxy."""
    return _render(points, height, pad, None, appearance)


def export_svg(points, out_path, appearance=None, *, height=96, pad=12):
    paths, width, scale = _layout(points, height, pad)
    svg = svgwrite.Drawing(str(out_path), size=(width, height))
    svg.viewbox(0, 0, width, height)
    profile = appearance or AppearanceProfile()
    color = svgwrite.rgb(*profile.ink_rgb)
    svg.add(svg.rect((0, 0), (width, height), fill=svgwrite.rgb(*profile.bg_rgb)))
    for path in paths:
        d = _diameters(path, appearance, scale) if appearance else np.full(len(path), 1.5)
        if len(path) == 1:
            svg.add(svg.circle(tuple(path[0]), float(d[0] / 2), fill=color))
        elif np.ptp(d) < 1e-6:
            svg.add(
                svg.polyline(
                    path.tolist(),
                    stroke=color,
                    stroke_width=float(d[0]),
                    fill="none",
                    stroke_linejoin="round",
                    stroke_linecap="round",
                )
            )
        else:
            for a, b, diameter in zip(path, path[1:], (d[1:] + d[:-1]) / 2):
                svg.add(
                    svg.line(
                        tuple(a),
                        tuple(b),
                        stroke=color,
                        stroke_width=float(diameter),
                        stroke_linecap="round",
                    )
                )
    svg.save()


def save_audit_grid(rows, out_path):
    """Rows contain reference, generated, held_out, appearance, writer_id, k,
    cer and writer_cos_sim. Geometry entries accept samples or point arrays.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("empty audit grid")
    labels = ["Real Reference", "Generated (Neutral)", "Generated (Appearance)", "Real Held-Out GT"]
    cell, row_h, header = 640, 240, 72
    sheet = Image.new("RGB", (4 * cell, header + len(rows) * row_h), "white")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=30)
    detail = ImageFont.load_default(size=24)
    draw.rectangle((0, 0, sheet.width, header), fill="#162a40")
    for i, label in enumerate(labels):
        draw.text((cell * i + 24, 18), label, font=title, fill="white")
    for i, row in enumerate(rows):
        y = header + i * row_h
        draw.rectangle((0, y, sheet.width, y + 48), fill="#e8eff6")
        caption = (
            f"Writer {row['writer_id']}     K = {row['k']}     CER {row['cer']:.2%}"
            f"     Style cosine {row['writer_cos_sim']:.3f}"
        )
        draw.text((24, y + 9), caption, font=detail, fill="#162a40")

        def neutral(p):
            return render_neutral(p, height=168, line_width=3.5, pad=20)

        images = [
            neutral(row["reference"]),
            neutral(row["generated"]),
            render_appearance(row["generated"], row["appearance"], height=168, pad=20),
            neutral(row["held_out"]),
        ]
        for j, pixels in enumerate(images):
            im = Image.fromarray(pixels)
            im.thumbnail((cell - 36, row_h - 60), Image.Resampling.LANCZOS)
            sheet.paste(
                im, (j * cell + (cell - im.width) // 2, y + 48 + (row_h - 48 - im.height) // 2)
            )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", dpi=(300, 300))
