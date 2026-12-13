"""Exercise real file paths, PDF primitives, topology and appearance recovery."""

import numpy as np
import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw

from handwriting import CanonicalStrokeSample, canonicalize_points
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.ingest import ingest_reference
from handwriting.ingest.pdf_extract import create_synthetic_stylus_pdf, extract_pdf_strokes
from handwriting.ingest.photo_derender import InkSightDerenderer, SkeletonTrajectoryDerenderer
from handwriting.repr.metrics import chamfer_distance
from handwriting.schema import stroke_slices


def _arches(pressure):
    t = np.linspace(0, 1, 81)
    xy = np.column_stack([2 * t, np.sin(t * 3)])
    radius = 0.023 + pressure * np.sin(6 * t)
    # Use the same canonical ink-density convention on both sides of the round trip.
    points, _ = canonicalize_points(
        np.vstack([xy, xy + [2.35, 0.05]]), np.tile(t == 1, 2), np.tile(radius, 2), y_down=False
    )
    return CanonicalStrokeSample("writer", "id", "nn", points)


@pytest.mark.parametrize("mode", ["stroked", "filled_polygon"])
def test_stylus_round_trip(tmp_path, mode):
    sample = _arches(0.01 if mode == "filled_polygon" else 0)
    path = tmp_path / "drawing.pdf"
    create_synthetic_stylus_pdf(sample, path, mode)
    with fitz.open(path) as pdf:
        assert [d["type"] for d in pdf[0].get_drawings()] == ["s" if mode == "stroked" else "f"] * 2
        assert not pdf[0].get_images()
    lines, profile = extract_pdf_strokes(path)
    assert len(lines) == 1
    line = lines[0]
    distance = chamfer_distance(sample, line)
    print(f"{mode} Chamfer {distance:.9f} x-height")
    assert distance < 0.04
    np.testing.assert_allclose(line.points, sample.points, atol=2e-5)
    assert profile.nib_width_rel == pytest.approx(2 * np.median(sample.points[:, 2]), abs=1e-5)
    assert (profile.pressure_gain > 0.2) == (mode == "filled_polygon")


def test_pdf_paths_and_line_order(tmp_path):
    path = tmp_path / "paths.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=300, height=300)
        page.draw_quad(fitz.Quad((25, 180), (70, 184), (22, 238), (77, 249)), width=3)
        page.draw_line((180, 25), (200, 100), color=(0, 0, 1), width=2)
        page.draw_bezier((10, 20), (30, 120), (80, 10), (120, 110), color=(0, 0, 1), width=2)
        page.draw_circle((50, 10), 2, color=None, fill=(0, 0, 1))
        doc.save(path)
    lines, _ = ingest_reference(path, "a字\nب", prefer_inksight=True)
    assert [s.text for s in lines] == ["a字", "ب"]
    upper, lower = lines
    assert upper.meta["origin_x"] == 10
    assert upper.meta["appearance"]["ink_rgb"] == (0, 0, 255)
    assert upper.meta["baseline_y"] < lower.meta["baseline_y"]
    spans = list(stroke_slices(upper.points[:, 3]))
    assert len(spans) == 3 and len(upper.points[spans[0]]) > 30
    assert len(upper.points[spans[1]]) == 1
    assert lower.meta["nib_width_px"] == pytest.approx(3)
    np.testing.assert_allclose(lower.points[0, :2], lower.points[-1, :2])
    with pytest.raises(ValueError, match="transcript"):
        ingest_reference(path, "one")


def test_unequal_polygon_sides_and_crossing_fallback(tmp_path):
    path = tmp_path / "unequal.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.draw_polyline(
            [(10, 10), (10, 45), (10, 80), (14, 80), (14, 10)],
            fill=(0, 0, 0),
            color=None,
            closePath=True,
        )
        page = doc.new_page()
        page.draw_polyline(
            [(10, 10), (36, 40), (32, 40), (14, 10)], fill=(0, 0, 0), color=None, closePath=True
        )
        doc.save(path)
    lines, _ = extract_pdf_strokes(path, page_indices=[1, 0])
    assert [line.meta["page_index"] for line in lines] == [1, 0]
    assert len(lines[0].points) > 5
    assert np.isfinite(lines[0].points).all()
    assert lines[1].meta["origin_x"] == pytest.approx(12)
    assert lines[1].meta["nib_width_px"] == pytest.approx(4)
    np.testing.assert_allclose(lines[1].points[:, 0], 0)


def _paper():
    im = Image.new("RGB", (320, 230), (249, 243, 225))
    draw = ImageDraw.Draw(im)
    for y in (15, 140):
        for x in (20, 145):
            draw.line([(x, y), (x + 38, y + 70), (x + 76, y)], (30, 45, 100), width=7)
    return im


@pytest.mark.parametrize("extension", ["png", "jpg", "jpeg", "webp"])
def test_paper_lines_color_width_and_scale(tmp_path, extension):
    path = tmp_path / f"paper.{extension}"
    _paper().save(path, quality=95)
    lines, app = ingest_reference(path, ["vv", "vv"])
    assert len(lines) == 2
    np.testing.assert_allclose(app.ink_rgb, (30, 45, 100), atol=18)
    np.testing.assert_allclose(app.bg_rgb, (249, 243, 225), atol=5)
    assert 0.06 < app.nib_width_rel < 0.2
    assert lines[0].meta["baseline_y"] < lines[1].meta["baseline_y"]
    for line in lines:
        assert line.text == "vv"
        assert line.points[:, 3].sum() >= 2
        assert 5 < line.meta["nib_width_px"] < 10
        np.testing.assert_allclose(np.percentile(line.points[:, 1], [10, 90]), [0, 1], atol=1e-5)


def test_crossing_follows_tangents_and_handles_blank():
    image = Image.new("L", (120, 120), 255)
    backend = SkeletonTrajectoryDerenderer()
    assert backend.derender(image)[0] == []
    draw = ImageDraw.Draw(image)
    draw.line((10, 60, 110, 60), fill=0, width=5)
    draw.line((60, 10, 60, 110), fill=0, width=5)
    lines, _ = backend.derender(np.asarray(image))
    assert len(lines) == 1
    paths = [lines[0].points[s, :2] for s in stroke_slices(lines[0].points[:, 3])]
    assert len(paths) == 2
    for path in paths:
        displacement = np.abs(path[-1] - path[0])
        assert displacement.min() < 0.05 and displacement.max() > 1


def test_mixed_pdf_per_page_and_optional_adapter(tmp_path):
    image = tmp_path / "photo.png"
    _paper().save(image)
    path = tmp_path / "mixed.pdf"
    with fitz.open() as doc:
        doc.new_page().draw_line((40, 30), (80, 120))
        page = doc.new_page(width=320, height=230)
        page.insert_image(page.rect, filename=str(image))
        doc.new_page()
        doc.save(path)
    lines, _ = ingest_reference(path)
    assert [(s.source, s.meta["page_index"]) for s in lines] == [
        ("pdf", 0),
        ("photo", 1),
        ("photo", 1),
    ]
    with pytest.raises(ImportError, match="TensorFlow.*InkSight"):
        InkSightDerenderer()
    with pytest.raises(ImportError, match="checkpoint"):
        ingest_reference(image, prefer_inksight=True)
    lines, _ = ingest_reference(
        image, "v", True, inksight_predictor=lambda rgb: [[[20, 15], [58, 85], [96, 15]]]
    )
    assert lines[0].source == "inksight" and lines[0].text == "v"
    with pytest.raises(ValueError, match="unsupported"):
        ingest_reference(tmp_path / "bad.txt")


@pytest.mark.parametrize("text", ["Hello", "ink", "Word"])
def test_filled_word_with_loops_and_retracing(tmp_path, text):
    sample = SyntheticWriterGenerator(seed=7, join_mode="none").generate(text)
    sample.points, _ = canonicalize_points(sample.points[:, :2], sample.points[:, 3], y_down=False)
    path = tmp_path / "word.pdf"
    create_synthetic_stylus_pdf(sample, path, "filled_polygon")
    lines, app = ingest_reference(path, text)
    assert len(lines) == 1
    error = chamfer_distance(sample, lines[0])
    print(f"{text} filled polygon Chamfer {error:.6f} x-height")
    assert error < 0.04
    assert app.nib_width_rel == pytest.approx(0.045, abs=0.003)


def test_uneven_paper_light_and_sensor_noise():
    rgb = np.asarray(_paper(), dtype=float)
    light = np.linspace(0.55, 1, rgb.shape[1])[None, :, None]
    noise = np.random.default_rng(12).normal(0, 4, rgb.shape)
    photo = np.clip(light * rgb + noise, 0, 255).astype(np.uint8)
    lines, app = SkeletonTrajectoryDerenderer().derender(photo)
    assert len(lines) == 2 and app.ink_rgb[2] > app.ink_rgb[0] + 35
    assert 0.08 < app.nib_width_rel < 0.2
    assert all(40 < line.meta["x_height"] < 70 for line in lines)
