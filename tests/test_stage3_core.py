"""Small synthetic references with known ink, paths and character coverage."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from handwriting.data.derender_filter import check_derender_quality, smooth_savgol_strokes
from handwriting.eval.amr import (
    AMRProfile,
    _otsu_threshold,
    estimate_amr_profile,
    format_iam_canvas,
    render_amr,
)
from handwriting.model.retrieval import select_char_rag_refs


def test_otsu_strict_split_and_uniform_input():
    for values in ([0, 0, 255, 255], [3, 5, 6, 187, 252, 253]):
        gray = np.array(values, np.uint8).reshape(2, -1)
        np.testing.assert_array_equal(gray < _otsu_threshold(gray), gray < 100)
    gray = np.full((3, 5), 72, np.uint8)
    assert not (gray < _otsu_threshold(gray)).any()


def test_amr_defaults_blank_low_contrast_and_empty_references():
    blank = np.full((32, 60), 255, np.uint8)
    faint = blank.copy()
    faint[12:16] = 241
    profile = estimate_amr_profile([blank, faint], target_height=32, velocity_beta=0.1)
    assert profile == AMRProfile(height=32, velocity_beta=0.1)
    with pytest.raises(FrozenInstanceError):
        profile.height = 40
    with pytest.raises(ValueError, match="reference"):
        estimate_amr_profile([])


def test_profile_ignores_padding_fringe_and_unusable_references():
    rgb = np.full((64, 60, 3), [244, 247, 250], np.uint8)
    rgb[29:34] = 200
    rgb[30:33] = [20, 40, 70]
    padded = np.pad(rgb, ((0, 0), (17, 26), (0, 0)), constant_values=252)
    blank = Image.new("L", (90, 64), 255)
    profile = estimate_amr_profile([padded, blank])
    assert profile == estimate_amr_profile([Image.fromarray(rgb)])
    assert profile == estimate_amr_profile([np.asarray(Image.fromarray(rgb).convert("RGBA"))])
    assert profile.nib_width_px == 4
    assert (profile.ink_rgb, profile.bg_rgb) == ((20, 40, 70), (244, 247, 250))
    assert (profile.ink_mean, profile.ink_std) == (37, 0)
    assert (profile.bg_mean, profile.bg_std) == (246, 0)
    assert 0.45 <= profile.edge_psf_sigma <= 1.3
    assert all(not isinstance(v, np.ndarray) for v in vars(profile).values())


def test_profile_pools_and_clamps_statistics():
    dark = np.full((64, 40), 160, np.uint8)
    light = np.full_like(dark, 255)
    dark[20:40] = 0
    light[20:40] = 220
    assert estimate_amr_profile([dark]).bg_mean == 180
    assert estimate_amr_profile([light]).ink_mean == 210
    pooled = estimate_amr_profile([dark, light])
    assert pooled == estimate_amr_profile([light, dark])
    assert pooled.nib_width_px == 8
    assert (pooled.ink_mean, pooled.ink_std, pooled.ink_rgb) == (110, 60, (110,) * 3)
    assert (pooled.bg_mean, pooled.bg_std, pooled.bg_rgb) == (207.5, 25, (208,) * 3)


def test_profile_resize_blur_and_tiny_marks():
    gray = np.full((32, 30), 245, np.uint8)
    gray[12:15] = 25
    native = estimate_amr_profile([gray], target_height=32)
    assert estimate_amr_profile([gray]).nib_width_px > native.nib_width_px
    assert native.edge_psf_sigma == pytest.approx(2 / np.sqrt(2 * np.pi))
    blurred = ndi.gaussian_filter(gray, 1.2)
    assert estimate_amr_profile([blurred], target_height=32).edge_psf_sigma > native.edge_psf_sigma
    dot = np.full((64, 16), 255, np.uint8)
    dot[30:32, 7:9] = 10
    assert estimate_amr_profile([dot]).nib_width_px == 2


def test_amr_reproducible_tinted_strokes_skip_lifts_and_ignore_pressure():
    points = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 0], [1, 1, 1]], float)
    profile = AMRProfile(ink_rgb=(12, 32, 90), bg_rgb=(245, 240, 230))
    rgb = render_amr(points, profile, seed=3)
    assert rgb.dtype == np.uint8 and rgb.shape == (64, 65, 3)
    pressure = np.insert(points, 2, [1, 17, 2, 0], axis=1)
    np.testing.assert_array_equal(rgb, render_amr(pressure, profile, seed=3))
    assert not np.array_equal(rgb, render_amr(points, profile, seed=4))
    assert rgb[32, 6, 2] > rgb[32, 6, 0] + 30
    np.testing.assert_allclose(rgb[:, 25:40].mean(axis=(0, 1)), profile.bg_rgb, atol=1)
    clean = replace(profile, bg_std=0)
    assert not np.array_equal(render_amr(points, clean, seed=3), render_amr(points, clean, seed=4))


def test_amr_speed_modulates_width_and_darkness_in_y_up_layout():
    points = np.array([[0, 0, 0], [0, 0.1, 0], [0, 0.2, 0], [0, 0.3, 0], [0, 0.4, 0], [0, 1, 1]])
    profile = AMRProfile(nib_width_px=4, velocity_beta=1, ink_std=0, bg_std=0, edge_psf_sigma=0)
    gray = render_amr(points, profile)[:, :, 0]
    fast, slow = gray[15], gray[45]
    assert (fast < 150).sum() == 4
    assert (slow < 150).sum() > (fast < 150).sum()
    assert fast[6] > slow[6] + 10
    larger = render_amr(points, profile, height=128, pad=12)
    assert (larger[30, :, 0] < 150).sum() == 8
    blurred = render_amr(points, replace(profile, edge_psf_sigma=1.3))
    assert blurred[15, 6, 0] > fast[6]


def test_amr_empty_paper_grain_and_single_point():
    profile = AMRProfile(bg_rgb=(110, 150, 210), bg_std=5)
    empty = render_amr(np.empty((0, 4)), profile, seed=23)
    assert empty.shape == (64, 64, 3)
    noise = np.random.default_rng(23).normal(0, 5, empty.shape)
    np.testing.assert_array_equal(empty, (profile.bg_rgb + noise).astype(np.uint8))
    dot = render_amr(np.array([[0, 0, 1]]), profile, supersample=2)
    assert dot[32, 6, 2] < 150


def test_amr_stroke_intensity_and_half_speed_dots():
    points = np.array([[0, 0, 1], [1, 1, 1]])
    profile = AMRProfile(nib_width_px=6, bg_std=0, edge_psf_sigma=0)
    rgb = render_amr(points, profile, seed=7, supersample=1)
    shifts = np.random.default_rng(7).uniform(-0.4, 0.4, 2) * profile.ink_std
    expected = 0.94 * (profile.ink_mean + shifts) + 0.06 * profile.bg_mean
    np.testing.assert_array_equal(rgb[[58, 6], [6, 58], 0], np.rint(expected))


@pytest.mark.parametrize("width", [37, 128])
def test_iam_canvas_narrow_and_exact_fit(width):
    img = Image.new("L", (width, 32), 35)
    actual = format_iam_canvas(np.asarray(img))
    expected = ImageOps.pad(img.convert("RGB").resize((width * 2, 64)), (256, 64), color="white")
    assert actual.mode == "RGB" and actual.size == (256, 64)
    np.testing.assert_array_equal(actual, expected)


def test_iam_canvas_wide_word_rounds_each_resize_and_centers():
    image = Image.new("RGB", (305, 64), (12, 34, 56))
    # DiffusionPen reduces to 285x59, then 265x54, then 245x49.
    expected = Image.new("RGB", (256, 64), "white")
    expected.paste((12, 34, 56), (5, 7, 250, 56))
    np.testing.assert_array_equal(format_iam_canvas(image), expected)
    assert format_iam_canvas(image, height=32, max_width=100).size == (100, 32)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("pressure", [True, False])
def test_savgol_per_stroke_pins_endpoints_and_preserves_metadata(dtype, pressure):
    first = np.array([[0, 0, 2, 0], [1, 0, 4, 0], [9, 7, 3, 0], [3, 0, 2, 0], [4, 0, 1, 1]])
    short = first[1:] + [40, 100, 0, 0]
    points = np.vstack([first, short, first + [80, 200, 0, 0]]).astype(dtype)
    if not pressure:
        points = points[:, [0, 1, 3]]
    before = points.copy()
    result = smooth_savgol_strokes(points)
    assert result.dtype == points.dtype and result.shape == points.shape
    np.testing.assert_array_equal(points, before)
    np.testing.assert_array_equal(result[:, 2:], points[:, 2:])
    np.testing.assert_array_equal(result[[0, 4, 9, 13]], points[[0, 4, 9, 13]])
    np.testing.assert_array_equal(result[5:9], points[5:9])
    # The middle coefficient of the five-point quadratic filter is 17/35.
    np.testing.assert_allclose(result[2, :2], [2 + 7 * 17 / 35, 7 * 17 / 35])
    np.testing.assert_allclose(result[9:, :2], result[:5, :2] + [80, 200], atol=1e-5)
    linear = smooth_savgol_strokes(points, window=3, polyorder=1)
    np.testing.assert_allclose(linear[2, :2], [2 + 7 / 3, 7 / 3])


@pytest.fixture
def line():
    image = np.full((32, 48), 255, np.uint8)
    image[10, 5:36] = 0
    return image, np.array([[5, 10, 0], [35, 10, 1]], float)


def test_quality_exact_geometry_uses_diagonal_lengths_and_excludes_lifts(line):
    gray, points = line
    gray[np.arange(14, 25), np.arange(6, 17)] = 0
    points = np.vstack([points, [6, 14, 0], [16, 24, 1]])
    pressure = np.insert(points, 2, [100, 0, 4, 7], axis=1)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    result = check_derender_quality(rgb, pressure, "a b", radius_px=0)
    assert result == check_derender_quality(gray, points, "a b", radius_px=0)
    assert result == dict(
        passed=True,
        coverage=1,
        precision=1,
        length_ratio=pytest.approx(1),
        num_strokes=2,
        strokes_per_char=1,
        trocr_cer=None,
        reasons=[],
    )


def test_quality_cer_strict_and_other_limits_inclusive(line):
    image, points = line
    assert check_derender_quality(image, points, "x", trocr_cer=0.149)["passed"]
    assert check_derender_quality(image, points, "x", trocr_cer=0.15)["reasons"] == ["trocr_cer"]
    result = check_derender_quality(
        Image.fromarray(image),
        points,
        "x",
        trocr_cer=0.15,
        cer_max=0.2,
        min_coverage=1,
        min_precision=1,
        length_ratio_bounds=(1, 1),
        max_strokes_per_char=1,
    )
    assert result["passed"] and result["trocr_cer"] == 0.15


def test_quality_radius_and_one_pixel_precision_dilation(line):
    image, points = line
    assert check_derender_quality(image, points + [0, 2, 0], "x")["passed"]
    result = check_derender_quality(image, points + [0, 3, 0], "x")
    assert result["coverage"] == 0 and result["precision"] == 1
    assert result["reasons"] == ["coverage"]
    partial = check_derender_quality(image, [[5, 10, 0], [30, 10, 1]], "x", radius_px=0)
    assert partial["coverage"] == pytest.approx(26 / 31)
    assert partial["reasons"] == ["coverage"]
    assert check_derender_quality(
        image, [[5, 10, 0], [30, 10, 1]], "x", radius_px=0, min_coverage=0.8
    )["passed"]


def test_quality_hallucination_retrace_and_fragmentation(line):
    image, points = line
    extra = np.vstack([points, [5, 22, 0], [15, 22, 1]])
    result = check_derender_quality(image, extra, "x")
    assert result["precision"] == pytest.approx(31 / 42)
    assert result["reasons"] == ["precision"]
    assert check_derender_quality(image, extra, "x", min_precision=0.7)["passed"]
    retraced = check_derender_quality(image, np.vstack([points, points]), "x")
    assert retraced["length_ratio"] == 2 and retraced["reasons"] == ["length_ratio"]
    fragments = np.vstack([points, [8, 10, 1], [35, 10, 1]])
    fragmented = check_derender_quality(image, fragments, " x ")
    assert fragmented["strokes_per_char"] == 3 and fragmented["reasons"] == ["strokes_per_char"]
    assert check_derender_quality(image, fragments, "x y")["passed"]


@pytest.mark.parametrize("end,ratio", [(29, 0.8), (47, 1.4)])
def test_quality_default_length_and_fragmentation_boundaries(line, end, ratio):
    image, _ = line
    path = np.array([[5, 10, 0], [end, 10, 1]] + [[5, 10, 1]] * 4)
    result = check_derender_quality(image, path, "a b", radius_px=12)
    assert result["length_ratio"] == ratio and result["strokes_per_char"] == 2.5
    assert result["passed"]


def test_quality_empty_masks_singletons_and_all_failures(line):
    image, points = line
    empty = np.empty((0, 3))
    assert smooth_savgol_strokes(empty).shape == (0, 3)
    result = check_derender_quality(image, empty, "")
    assert not result["passed"] and result["num_strokes"] == 0
    assert result["coverage"] == result["precision"] == result["length_ratio"] == 0
    dot = check_derender_quality(image, np.array([[5, 10, 1]]), " ", radius_px=0)
    assert dot["precision"] == 1 and dot["coverage"] == pytest.approx(1 / 31)
    blank = np.full_like(image, 255)
    failed = check_derender_quality(blank, np.tile(points, (3, 1)), "", trocr_cer=0.5)
    assert not failed["passed"] and failed["precision"] == failed["coverage"] == 0
    assert set(failed["reasons"]) == {
        "trocr_cer",
        "coverage",
        "precision",
        "length_ratio",
        "strokes_per_char",
    }


def test_rag_rare_features_document_frequency_and_marginal_gain():
    # Repeated occurrences in one document count once. Rare b outranks common a.
    assert select_char_rag_refs(["ax", "bbbb", "a", "a"], "ab", max_refs=2) == [1, 2]
    # After the first choice, the unseen pair ab outweighs the lone c.
    refs = ["a bXYZ", "c", "ab", "a bXYZ"]
    assert select_char_rag_refs(refs, "abXYZc", max_refs=3) == [0, 2, 1]
    # Gain takes priority over cost, then gain per token, then index.
    assert select_char_rag_refs(["b", "ab----", "a"], "ab", max_refs=1) == [1]
    assert select_char_rag_refs(["ax", "a", "a"], "a", max_refs=1) == [1]


def test_rag_whitespace_and_boundary_pairs():
    refs = ["z", "   ", "a", "a ", " b"]
    assert select_char_rag_refs(refs, "  \t", max_refs=1) == [0]
    assert select_char_rag_refs(refs, "a b", max_refs=2) == [4, 3]
    assert select_char_rag_refs(["", "a", "b"], "", max_refs=2) == [0, 1]


def test_rag_token_sources_callbacks_and_budget_across_phases():
    refs = [
        SimpleNamespace(text="ab", pen=range(6), points=range(1)),
        SimpleNamespace(text="a", points=range(3)),
        SimpleNamespace(text="b", pen=range(2)),
        SimpleNamespace(text="z", pen=range(0)),
    ]
    assert select_char_rag_refs(refs, "ab", max_tokens=5) == [2, 1, 3]
    pairs = [("a", 9), ("ab", 4), ("z", 1), ("xyz", 2)]
    assert select_char_rag_refs(
        pairs, "ab", max_tokens=5, text_fn=lambda x: x[0], token_len_fn=lambda x: x[1]
    ) == [1, 2]
    assert select_char_rag_refs(["abc", "ab", "a", ""], "abc", max_tokens=21) == [1, 3]


def test_rag_style_fill_is_normalized_maximin_with_index_ties():
    refs = ["a", "b", "c", "d", "e"]
    styles = np.array([[2, 0], [-1, 0], [-20, 1], [0, 4], [0, -3]], float)
    original = styles.copy()
    assert select_char_rag_refs(refs, "a", style_embeddings=styles, max_refs=3) == [0, 1, 3]
    np.testing.assert_array_equal(styles, original)
    assert select_char_rag_refs(refs, "", style_embeddings=styles, max_tokens=30) == [0, 1, 3]
    assert select_char_rag_refs(refs, "", style_embeddings=np.zeros_like(styles)) == list(range(5))
    with pytest.raises(ValueError, match="embedding"):
        select_char_rag_refs(refs, "a", style_embeddings=styles[:-1])


def test_rag_fallback_prefers_novel_initial_and_length_spread():
    refs = ["ab", "ac", "xy", "longest", "mid!", "pq"]
    expected = [0, 3, 4, 2, 5, 1]
    assert select_char_rag_refs(refs, "ab") == expected
    assert select_char_rag_refs(refs, "ab", max_refs=4) == expected[:4]
    assert len(select_char_rag_refs(["a"] * 20, "a")) == 15


def test_rag_empty_budget_and_explicit_overflow():
    assert select_char_rag_refs([], "x") == []
    assert select_char_rag_refs(["x"], "x", max_refs=0) == []
    refs = ["xx", "a", "b"]
    assert select_char_rag_refs(refs, "x", max_tokens=9) == []
    assert select_char_rag_refs(refs, "x", max_tokens=9, allow_overflow=True) == [1]
    assert select_char_rag_refs(refs, "x", max_tokens=10, allow_overflow=True) == [1]
