"""Appearance-matched ink from reference statistics and y-up pen trajectories."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi

from ..ingest._lines import median_rgb
from ..ingest.photo_derender import _rgb, _thin
from .renderer import _layout


@dataclass(frozen=True)
class AMRProfile:
    """Reference statistics measured in pixels at the profile height."""

    nib_width_px: float = 2.4
    nib_rel_xheight: float = 0.0
    velocity_beta: float = 0.3
    ink_mean: float = 45.0
    ink_std: float = 22.0
    bg_mean: float = 248.0
    bg_std: float = 4.0
    edge_psf_sigma: float = 0.45
    ink_rgb: tuple[int, int, int] = (45, 45, 45)
    bg_rgb: tuple[int, int, int] = (248, 248, 248)
    height: int = 64


def _otsu_threshold(gray: np.ndarray) -> float:
    """Split uint8 intensities for a strict gray < threshold ink test."""
    counts = np.bincount(gray.ravel(), minlength=256)
    levels = np.flatnonzero(counts)
    if len(levels) < 2:
        return float(levels[0]) if len(levels) else 0.0

    # Only occupied levels can change the partition. Split in the gap so that
    # even a two-color image includes its darkest level in the ink class.
    weights = counts[levels].astype(float)
    left = weights.cumsum()[:-1]
    right = gray.size - left
    sums = (levels * weights).cumsum()
    delta = sums[:-1] / left - (sums[-1] - sums[:-1]) / right
    i = np.argmax(left * right * delta**2)
    return float((levels[i] + levels[i + 1]) / 2)


def _reference_image(image, height):
    rgb = Image.fromarray(_rgb(image))
    gray = np.asarray(rgb.convert("L"))
    content = np.flatnonzero(gray.min(axis=0) < 252)
    if len(content) >= 4:
        rgb = rgb.crop((int(content[0]), 0, int(content[-1]) + 1, rgb.height))
    width = max(1, round(rgb.width * height / rgb.height))
    rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(rgb), np.asarray(rgb.convert("L"))


def _edge_sigma(gray, ink, contrast):
    gray = gray.astype(float)
    gradients = [ndi.correlate1d(gray, [-0.5, 0, 0.5], axis=axis) for axis in (0, 1)]
    boundary = ndi.binary_dilation(ink) ^ ndi.binary_erosion(ink)
    slope = np.median(np.hypot(*gradients)[boundary])
    return contrast / (np.sqrt(2 * np.pi) * max(slope, 1e-6))


def estimate_amr_profile(
    ref_images, *, target_height: int = 64, velocity_beta: float = 0.3
) -> AMRProfile:
    """Pool ink and paper pixels across usable references, retaining only summaries."""
    if not len(ref_images):
        raise ValueError("expected at least one reference image")
    if target_height < 1:
        raise ValueError("target_height must be positive")

    widths, rel_widths, sigmas = [], [], []
    inks, papers, ink_colors, paper_colors = [], [], [], []
    for image in ref_images:
        rgb, gray = _reference_image(image, target_height)
        ink = gray < _otsu_threshold(gray)
        if not ink.any():
            continue
        paper = ~ndi.binary_dilation(ink, iterations=2)
        if not paper.any():
            paper = ~ink
        contrast = gray[paper].mean() - gray[ink].mean()
        if contrast < 15:
            continue

        distance = ndi.distance_transform_edt(ink)
        skeleton = _thin(ink) > 0
        radii = distance[skeleton] if skeleton.any() else np.array([distance.max()])
        word_w = 2 * np.median(radii)
        widths.append(2 * radii)
        ys = np.nonzero(skeleton)[0] if skeleton.any() else np.nonzero(ink)[0]
        xh = float(np.percentile(ys, 85) - np.percentile(ys, 15))
        if xh >= 6.0:
            rel_widths.append(word_w / xh)
        sigmas.append(_edge_sigma(gray, ink, contrast))
        # Sample core ink pixels (darkest half / skeleton) to avoid anti-aliased fringe washout.
        ink_vals = gray[ink]
        core_cut = np.percentile(ink_vals, 35)
        core_mask = ink & (gray <= core_cut)
        if not core_mask.any():
            core_mask = ink
        inks.append(gray[core_mask])
        papers.append(gray[paper])
        ink_colors.append(rgb[core_mask])
        paper_colors.append(rgb[paper])

    if not widths:
        return AMRProfile(height=target_height, velocity_beta=velocity_beta)

    ink_values, bg_values = np.concatenate(inks), np.concatenate(papers)
    return AMRProfile(
        height=target_height,
        velocity_beta=velocity_beta,
        nib_width_px=float(np.clip(np.median(np.concatenate(widths)), 1, 8)),
        nib_rel_xheight=float(np.clip(np.median(rel_widths), 0.04, 0.35)) if rel_widths else 0.0,
        ink_mean=float(np.clip(ink_values.mean(), 0, 210)),
        ink_std=float(np.clip(ink_values.std(), 0, 60)),
        bg_mean=float(np.clip(bg_values.mean(), 180, 255)),
        bg_std=float(np.clip(bg_values.std(), 0, 25)),
        ink_rgb=median_rgb(np.concatenate(ink_colors)),
        bg_rgb=median_rgb(np.concatenate(paper_colors)),
        edge_psf_sigma=float(np.clip(np.median(sigmas), 0.45, 1.3)),
    )


def _arc_speed(path):
    if len(path) < 2:
        return np.array([0.5])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    speed = np.clip(steps / max(np.percentile(steps, 90), 1e-6), 0, 1)
    # Each segment ends at its sample. Extend the first speed to the first cap.
    return np.r_[speed[0], speed]


def render_amr(
    points: np.ndarray,
    profile: AMRProfile,
    *,
    height: int = 64,
    pad: int = 6,
    supersample: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Render seeded RGB ink without using pressure or reference textures."""
    if supersample < 1 or profile.height < 1:
        raise ValueError("supersample and profile height must be positive")
    paths, width, _ = _layout(points, height, pad)
    rng = np.random.default_rng(seed)
    w0 = profile.nib_width_px * (height / profile.height)
    if profile.nib_rel_xheight > 0 and paths:
        all_y = np.concatenate([p[:, 1] for p in paths if len(p)])
        xh = float(np.percentile(all_y, 85) - np.percentile(all_y, 15))
        if xh >= 6.0 * (height / 64.0):
            w0 = float(np.clip(profile.nib_rel_xheight * xh, 1.0, 12.0))
    image = Image.new("RGB", (width * supersample, height * supersample), profile.bg_rgb)
    draw = ImageDraw.Draw(image)
    for path in paths:
        speed = _arc_speed(path)
        diameters = supersample * w0 * (1 + profile.velocity_beta * (1 - speed))
        shift = rng.uniform(-0.4, 0.4) * profile.ink_std
        ink = np.asarray(profile.ink_rgb) * (1 + shift / max(profile.ink_mean, 1))
        ink = np.clip(ink, 0, 240)
        colors = ink + 0.12 * speed[:, None] * (profile.bg_mean - ink)
        coords = (path + 0.5) * supersample - 0.5
        for i, ((x, y), diameter, color) in enumerate(zip(coords, diameters, np.rint(colors))):
            fill = tuple(map(int, color))
            r = max(0, diameter - 1) / 2
            draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)
            if i:
                draw.line([tuple(coords[i - 1]), (x, y)], fill=fill, width=max(1, round(diameter)))

    arr = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), dtype=float)
    # Subtract the implicit ~0.45 px blur of supersampled Lanczos downsampling.
    sigma = float(np.sqrt(max(0.0, profile.edge_psf_sigma**2 - (0.45 if supersample > 1 else 0.0) ** 2)))
    if sigma > 0.05:
        arr = ndi.gaussian_filter(arr, sigma=(sigma, sigma, 0))
    arr += rng.normal(0, profile.bg_std, arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def format_iam_canvas(image, *, height: int = 64, max_width: int = 256) -> Image.Image:
    """Match DiffusionPen's IAM word resize and centered white padding."""
    if height < 1 or max_width < 1:
        raise ValueError("canvas dimensions must be positive")
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    image = image.convert("RGB")
    width = max(1, int(image.width * height / image.height))
    image = image.resize((width, height))
    if width <= max_width:
        return ImageOps.pad(image, (max_width, height), color="white")

    # The loader truncates the new height at every 20-pixel reduction.
    while image.width > max_width:
        width = image.width - 20 if image.width > 20 else max_width
        image = image.resize((width, max(1, int(image.height * (width / image.width)))))
    canvas = Image.new("RGB", (max_width, height), "white")
    canvas.paste(image, ((max_width - image.width) // 2, (height - image.height) // 2))
    return canvas
