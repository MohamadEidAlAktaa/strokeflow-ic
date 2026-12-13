"""Route each reference page to the highest fidelity available representation."""

from pathlib import Path

import pymupdf as fitz
from PIL import Image

from ._lines import summarize
from .pdf_extract import _extract_page
from .photo_derender import InkSightDerenderer, SkeletonTrajectoryDerenderer


def ingest_reference(path, transcript=None, prefer_inksight=False, *, inksight_predictor=None):
    """Return ordered lines and a shared profile. Supply one transcript per line."""
    path = Path(path)
    backend = None

    def raster(image, page=None):
        nonlocal backend
        if backend is None:
            backend = (
                InkSightDerenderer(inksight_predictor)
                if prefer_inksight
                else SkeletonTrajectoryDerenderer()
            )
        return backend.derender(image, name=path.stem, page=page)

    if path.suffix.lower() == ".pdf":
        lines = []
        with fitz.open(path) as doc:
            for page in doc:
                extracted = _extract_page(page, path.stem)
                if not extracted:
                    pix = page.get_pixmap(dpi=180)
                    extracted, _ = raster(
                        Image.frombytes("RGB", (pix.width, pix.height), pix.samples), page.number
                    )
                lines.extend(extracted)
        appearance = summarize(lines)
    elif path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        lines, appearance = raster(path)
    else:
        raise ValueError(f"unsupported reference type: {path.suffix}")
    if transcript is not None:
        texts = transcript.splitlines() if isinstance(transcript, str) else list(transcript)
        if len(texts) != len(lines):
            raise ValueError(f"expected {len(lines)} transcript lines, got {len(texts)}")
        for line, text in zip(lines, texts):
            line.text = text
    return lines, appearance
