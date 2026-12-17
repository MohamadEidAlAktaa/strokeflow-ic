"""Parallel Google InkSight-Small-p offline-to-online derendering worker on Modal GPUs."""

from __future__ import annotations

import json
import os
import re
import time
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-inksight")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

inksight_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "tensorflow[and-cuda]==2.17.0",
        "tensorflow-text==2.17.0",
        "tf-keras==2.17.0",
        "huggingface_hub>=0.23,<0.26",
        "numpy>=1.26,<2.0",
        "pillow",
        "scipy",
        "matplotlib",
    )
    .env(
        {
            "HF_HOME": "/vol/cache/hf",
            "TF_CPP_MIN_LOG_LEVEL": "2",
            "TF_FORCE_GPU_ALLOW_GROWTH": "true",
            "XLA_FLAGS": "--xla_gpu_autotune_level=0 --xla_disable_hlo_passes=custom-kernel-fusion-rewriter,custom-kernel-fusion-autotuner",
            "MPLBACKEND": "Agg",
        }
    )
)

_TOKEN_RE = re.compile(r"<ink_token_(\d+)>")


def _tight_crop_and_pad(pil_img, pad_margin: int = 4, target: int = 224):
    """Crop white outer padding from an IAM/CVL word image and aspect-pad to 224x224."""
    import numpy as np
    from PIL import Image

    rgb = pil_img.convert("RGB")
    arr = np.asarray(rgb)
    gray = arr.mean(axis=2)
    mask = gray < 245
    h, w = gray.shape
    if mask.any():
        ys, xs = np.nonzero(mask)
        x0 = max(0, int(xs.min()) - pad_margin)
        x1 = min(w, int(xs.max()) + pad_margin + 1)
        y0 = max(0, int(ys.min()) - pad_margin)
        y1 = min(h, int(ys.max()) + pad_margin + 1)
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    crop = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    ratio = min(target / max(1, cw), target / max(1, ch))
    nw = max(1, int(round(cw * ratio)))
    nh = max(1, int(round(ch * ratio)))
    resized = crop.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (target, target), (255, 255, 255))
    dx = (target - nw) // 2
    dy = (target - nh) // 2
    canvas.paste(resized, (dx, dy))
    return canvas, (x0, y0, ratio, dx, dy)


def _detokenize_to_orig(text: str, meta: tuple[int, int, float, int, int]) -> list[list[list[float]]]:
    """Decode InkSight <ink_token_N> stream back to original image pixel coordinates."""
    x0, y0, ratio, dx, dy = meta
    tokens = [int(m) for m in _TOKEN_RE.findall(text)]
    coord_len = 224
    stride = coord_len + 1
    start_tok = stride * 2
    strokes: list[list[list[float]]] = []
    cur: list[list[float]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == start_tok:
            if cur:
                strokes.append(cur)
                cur = []
            i += 1
        elif i + 1 < n and tokens[i + 1] != start_tok:
            x = tok
            y = tokens[i + 1] - stride
            if 0 <= x <= coord_len and 0 <= y <= coord_len:
                ox = (x - dx) / ratio + x0
                oy = (y - dy) / ratio + y0
                cur.append([round(float(ox), 2), round(float(oy), 2)])
            i += 2
        else:
            i += 1
    if cur:
        strokes.append(cur)
    return strokes


def _encode_jpeg_bytes(pil_img) -> bytes:
    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@app.function(
    image=inksight_image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=3600,
)
def derender_shard(
    items: list[dict],
    *,
    batch_size: int = 16,
    use_text_prompt: bool = True,
    out_path: str | None = None,
) -> dict:
    """Derender a list of {'id', 'jpeg', 'text', 'writer_id'} dicts via InkSight-Small-p."""
    import tensorflow as tf
    import tensorflow_text  # noqa: F401
    from huggingface_hub import snapshot_download
    from PIL import Image

    print(f"GPUs: {tf.config.list_physical_devices('GPU')}, items={len(items)}", flush=True)
    model_dir = Path("/vol/checkpoints/sota/inksight_small_p")
    if not (model_dir / "saved_model.pb").exists():
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download("Derendering/InkSight-Small-p", local_dir=str(model_dir))
        vol.commit()

    t_load = time.perf_counter()
    model = tf.saved_model.load(str(model_dir))
    cf = model.signatures["serving_default"]
    print(f"Loaded InkSight-Small-p in {time.perf_counter() - t_load:.1f}s", flush=True)

    # Probe whether serving_default accepts batch_size > 1 or strictly 1
    def run_batch(jpegs: list[bytes], prompts: list[str]) -> list[str]:
        t_txt = tf.constant(prompts, dtype=tf.string)
        t_img = tf.reshape(tf.constant(jpegs, dtype=tf.string), (-1, 1))
        out = cf(input_text=t_txt, **{"image/encoded": t_img})
        raw = out["output_0"].numpy()
        return [raw[i][0].decode("utf-8", errors="replace") for i in range(len(prompts))]

    # Prepare padded 224x224 JPEGs + inverse transform metadata
    prepared = []
    for it in items:
        img = Image.open(BytesIO(it["jpeg"]))
        padded, meta = _tight_crop_and_pad(img)
        txt = (it.get("text") or "").strip()
        prompt = f"Derender the ink: {txt}" if (use_text_prompt and txt) else "Derender the ink."
        prepared.append((it, _encode_jpeg_bytes(padded), meta, prompt))

    # Determine effective batch size on first call (fallback to 1 if SavedModel fixes batch dim)
    eff_bs = min(batch_size, max(1, len(prepared)))
    if eff_bs > 1:
        try:
            _ = run_batch([p[1] for p in prepared[:eff_bs]], [p[3] for p in prepared[:eff_bs]])
            print(f"Batched serving_default OK at batch_size={eff_bs}", flush=True)
        except Exception as e:
            print(f"Batch size {eff_bs} failed ({e}); probing 1", flush=True)
            eff_bs = 1

    t0 = time.perf_counter()
    results = []
    empty_count = 0
    fallback_hits = 0
    for start in range(0, len(prepared), eff_bs):
        chunk = prepared[start : start + eff_bs]
        outs = run_batch([c[1] for c in chunk], [c[3] for c in chunk])
        for (it, jpg224, meta, _), raw_txt in zip(chunk, outs):
            strokes = _detokenize_to_orig(raw_txt, meta)
            used_fallback = False
            if not strokes:
                # Try vanilla fallback
                fb_txt = run_batch([jpg224], ["Derender the ink."])[0]
                strokes = _detokenize_to_orig(fb_txt, meta)
                if strokes:
                    fallback_hits += 1
                    used_fallback = True
                else:
                    empty_count += 1
            results.append(
                {
                    "id": it["id"],
                    "writer_id": it.get("writer_id"),
                    "text": it.get("text"),
                    "strokes": strokes,
                    "fallback": used_fallback,
                }
            )
        if True:
            dt = time.perf_counter() - t0
            done = start + len(chunk)
            print(
                f"  {done}/{len(prepared)} ({done / max(dt, 1e-6):.2f} words/s, dt={dt:.1f}s, empty={empty_count}, fb={fallback_hits})",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    stats = {
        "n": len(results),
        "elapsed_s": round(elapsed, 2),
        "words_per_sec": round(len(results) / max(elapsed, 1e-6), 3),
        "eff_batch_size": eff_bs,
        "empty": empty_count,
        "fallback_hits": fallback_hits,
    }
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row) + "\n")
        vol.commit()
        stats["out_path"] = out_path
        return stats
    stats["results"] = results
    return stats


# Helper running on CPU with PyTorch (tiny cached image) to slice IAM .pt into JPEG payloads
torch_slice_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "pillow", "numpy", "scipy", "matplotlib")
    .pip_install("pymupdf", "svgwrite", "einops", "scikit-learn", "pyyaml")
    .env({"PYTHONPATH": "/app/src", "MPLBACKEND": "Agg"})
    .add_local_dir(ROOT / "src", "/app/src", ignore=["**/__pycache__/**"])
)


@app.function(image=torch_slice_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=600)
def load_iam_pilot_items(split: str = "train", limit: int = 64) -> list[dict]:
    import torch

    data = torch.load(f"/vol/data/iam/{split}_word_IAM.pt", map_location="cpu", weights_only=False)
    items = []
    # Pick diverse non-empty words (len >= 2)
    step = max(1, len(data) // (limit * 2))
    for idx in range(0, len(data), step):
        img, text, wid, path = data[idx]
        if len(text.strip()) < 2:
            continue
        buf = BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=95)
        items.append(
            {
                "id": f"{split}_{idx}",
                "idx": idx,
                "writer_id": int(wid),
                "text": str(text),
                "jpeg": buf.getvalue(),
            }
        )
        if len(items) >= limit:
            break
    return items


@app.function(image=torch_slice_image, cpu=2, memory=8192, volumes={"/vol": vol}, timeout=300)
def evaluate_pilot_geometry(items: list[dict], results: list[dict]) -> tuple[dict, bytes]:
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    from handwriting.data.derender_filter import check_derender_quality

    passed = 0
    covs, precs, lrs, spcs = [], [], [], []
    reasons_hist: dict[str, int] = {}
    grid_rows = []
    for it, res in zip(items, results):
        img = np.asarray(Image.open(BytesIO(it["jpeg"])).convert("RGB"))
        strokes = res["strokes"]
        pts_list = []
        for s in strokes:
            if not s:
                continue
            arr = np.asarray(s, dtype=np.float32)
            pen = np.zeros((len(arr), 1), dtype=np.float32)
            pen[-1, 0] = 1.0
            pts_list.append(np.hstack([arr, pen]))
        pts = np.vstack(pts_list) if pts_list else np.empty((0, 3), dtype=np.float32)
        q = check_derender_quality(img, pts, it["text"])
        if q["passed"]:
            passed += 1
        else:
            for r in q["reasons"]:
                key = r.split("=")[0].split("(")[0].strip()
                reasons_hist[key] = reasons_hist.get(key, 0) + 1
        covs.append(q["coverage"])
        precs.append(q["precision"])
        lrs.append(q["length_ratio"])
        spcs.append(q["strokes_per_char"])
        if len(grid_rows) < 12:
            grid_rows.append((img, strokes, it["text"], q))

    fig, axes = plt.subplots(len(grid_rows), 2, figsize=(9, 1.35 * len(grid_rows)))
    for i, (img, strokes, text, q) in enumerate(grid_rows):
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"GT: {text!r}", fontsize=8)
        axes[i, 0].axis("off")
        axes[i, 1].imshow(np.full_like(img, 255))
        for s in strokes:
            a = np.asarray(s)
            axes[i, 1].plot(a[:, 0], a[:, 1], linewidth=1.6)
        axes[i, 1].set_xlim(0, img.shape[1])
        axes[i, 1].set_ylim(img.shape[0], 0)
        tag = "PASS" if q["passed"] else "FAIL"
        axes[i, 1].set_title(
            f"{tag} cov={q['coverage']:.2f} prec={q['precision']:.2f} lr={q['length_ratio']:.2f} spc={q['strokes_per_char']:.2f}",
            fontsize=7.5,
            color="green" if q["passed"] else "red",
        )
        axes[i, 1].axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    summary = {
        "n": len(items),
        "geom_passed": passed,
        "geom_yield": round(passed / max(1, len(items)), 4),
        "median_coverage": round(float(np.median(covs)), 4),
        "median_precision": round(float(np.median(precs)), 4),
        "median_length_ratio": round(float(np.median(lrs)), 4),
        "median_strokes_per_char": round(float(np.median(spcs)), 4),
        "fail_reasons": reasons_hist,
    }
    return summary, buf.getvalue()


@app.local_entrypoint()
def main(pilot: int = 64, batch_size: int = 16):
    items = load_iam_pilot_items.remote("train", pilot)
    out = derender_shard.remote(items, batch_size=batch_size, use_text_prompt=True)
    results = out.pop("results")
    geom, png = evaluate_pilot_geometry.remote(items, results)
    out_dir = ROOT / "outputs" / "stage3_0"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inksight_pilot_stats.json").write_text(json.dumps({"speed": out, "geom": geom}, indent=2) + "\n")
    (out_dir / "inksight_pilot.png").write_bytes(png)
    print("Speed:", json.dumps(out, indent=2))
    print("Geometry:", json.dumps(geom, indent=2))
