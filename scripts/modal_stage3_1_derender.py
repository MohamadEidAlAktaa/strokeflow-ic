"""Stage 3.1a: Split IAM-train (300 train / 39 val), sample complete lines (~90 words/writer), and derender via InkSight-Small-p in parallel."""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import time
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-stage3-1-derender")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

# Exact cached TF 2.17 InkSight image (zero rebuild!)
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

# Minimal cached PyTorch CPU image for splitting & packing JPEGs
prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "pillow", "numpy")
)

_TOKEN_RE = re.compile(r"<ink_token_(\d+)>")


def _parse_line_word(path_str: str) -> tuple[str, int]:
    stem = Path(path_str).stem  # e.g., a01-000u-00-00
    parts = stem.split("-")
    if len(parts) >= 4 and parts[3].isdigit():
        return "-".join(parts[:3]), int(parts[3])
    return stem, 0


def _tight_crop_horiz(pil_img, thresh: int = 250, margin: int = 2):
    import numpy as np

    rgb = pil_img.convert("RGB")
    gray = np.asarray(rgb).mean(axis=2)
    cols = np.flatnonzero(gray.min(axis=0) < thresh)
    if len(cols) < 2:
        return rgb
    return rgb.crop((max(0, int(cols[0]) - margin), 0, min(rgb.width, int(cols[-1]) + 1 + margin), rgb.height))


@app.function(image=prep_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=900)
def prepare_iam_train_shards(max_words_per_writer: int = 90, n_val_writers: int = 39) -> dict:
    """Strictly split IAM train's 339 writers (300 train / 39 val) and pack complete lines up to cap/writer."""
    import torch

    out_dir = VOL / "data" / "iam" / "stage3_1_iam"
    mpath = out_dir / "manifest.json"
    zpath = out_dir / "words_jpegs.zip"
    if mpath.exists() and zpath.exists():
        m = json.loads(mpath.read_text())
        print(f"Reusing cached Stage 3.1a IAM manifest: {m['stats']}", flush=True)
        return m["stats"]

    data = torch.load("/vol/data/iam/train_word_IAM.pt", map_location="cpu", weights_only=False)
    by_writer_line: dict[int, dict[str, list[tuple[int, int, str, str]]]] = defaultdict(lambda: defaultdict(list))
    for idx, (img, text, wid, path) in enumerate(data):
        t = str(text).strip()
        if not t or len(t) > 24:
            continue
        line_id, w_pos = _parse_line_word(str(path))
        by_writer_line[int(wid)][line_id].append((w_pos, idx, t, Path(str(path)).stem))

    writers = sorted(by_writer_line.keys())
    rng = random.Random(42)
    shuffled = list(writers)
    rng.shuffle(shuffled)
    val_writers = sorted(shuffled[:n_val_writers])
    train_writers = sorted(shuffled[n_val_writers:])
    val_set = set(val_writers)

    # For each writer, keep complete lines shuffled until reaching ~max_words_per_writer (preferring lines with >=2 alnum words)
    selected = []
    # Also keep reusable cached strokes from amr_gate/strokes.jsonl to avoid redundant GPU work!
    for wid in writers:
        split = "val" if wid in val_set else "train"
        lines = []
        for lid, words in by_writer_line[wid].items():
            words_sorted = sorted(words, key=lambda x: x[0])
            alnum_count = sum(1 for _, _, t, _ in words_sorted if len(t) >= 2 and any(c.isalnum() for c in t))
            if alnum_count == 0:
                continue
            lines.append((lid, words_sorted))
        rng.shuffle(lines)
        count = 0
        for lid, words_sorted in lines:
            if count >= max_words_per_writer:
                break
            for w_pos, idx, t, stem in words_sorted:
                # Skip lone tiny punctuation unless part of a line (keep len>=2 or alnum so every word is clean)
                if not any(c.isalnum() for c in t) and len(t) == 1:
                    continue
                selected.append(
                    {
                        "idx": idx,
                        "writer_id": wid,
                        "split": split,
                        "line_id": lid,
                        "word_pos": w_pos,
                        "stem": stem,
                        "text": t,
                    }
                )
                count += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for it in selected:
            im = _tight_crop_horiz(data[it["idx"]][0])
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=95)
            zf.writestr(f"{it['idx']}.jpg", buf.getvalue())

    split_hash = hashlib.sha256(json.dumps({"train": train_writers, "val": val_writers}).encode()).hexdigest()
    stats = {
        "n_train_writers": len(train_writers),
        "n_val_writers": len(val_writers),
        "n_words_total": len(selected),
        "n_words_train": sum(1 for x in selected if x["split"] == "train"),
        "n_words_val": sum(1 for x in selected if x["split"] == "val"),
        "n_unique_lines": len({(x["writer_id"], x["line_id"]) for x in selected}),
        "max_words_per_writer": max_words_per_writer,
        "split_hash": split_hash,
    }
    manifest = {"train_writers": train_writers, "val_writers": val_writers, "stats": stats, "items": selected}
    mpath.write_text(json.dumps(manifest))
    vol.commit()
    print(f"Prepared Stage 3.1a IAM zip ({zpath.stat().st_size/1e6:.1f} MB): {stats}", flush=True)
    return stats


def _tight_crop_and_pad_224(pil_img, pad_margin: int = 4, target: int = 224):
    import numpy as np
    from PIL import Image

    rgb = pil_img.convert("RGB")
    gray = np.asarray(rgb).mean(axis=2)
    mask = gray < 245
    h, w = gray.shape
    if mask.any():
        ys, xs = np.nonzero(mask)
        x0, x1 = max(0, int(xs.min()) - pad_margin), min(w, int(xs.max()) + pad_margin + 1)
        y0, y1 = max(0, int(ys.min()) - pad_margin), min(h, int(ys.max()) + pad_margin + 1)
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    crop = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    ratio = min(target / max(1, cw), target / max(1, ch))
    nw, nh = max(1, int(round(cw * ratio))), max(1, int(round(ch * ratio)))
    resized = crop.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (target, target), (255, 255, 255))
    dx, dy = (target - nw) // 2, (target - nh) // 2
    canvas.paste(resized, (dx, dy))
    return canvas, (x0, y0, ratio, dx, dy)


def _detok(text: str, meta):
    x0, y0, ratio, dx, dy = meta
    tokens = [int(m) for m in _TOKEN_RE.findall(text)]
    strokes, cur = [], []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == 450:
            if cur:
                strokes.append(cur)
                cur = []
            i += 1
        elif i + 1 < n and tokens[i + 1] != 450:
            x, y = tok, tokens[i + 1] - 225
            if 0 <= x <= 224 and 0 <= y <= 224:
                cur.append([round((x - dx) / ratio + x0, 2), round((y - dy) / ratio + y0, 2)])
            i += 2
        else:
            i += 1
    if cur:
        strokes.append(cur)
    return strokes


@app.function(image=inksight_image, gpu="L40S", volumes={"/vol": vol}, timeout=3600, max_containers=16)
def derender_iam_shard(shard_idx: int, n_shards: int, batch_size: int = 16) -> dict:
    """Resumable length-bucketed InkSight-Small-p worker with periodic checkpointing."""
    import tensorflow as tf
    import tensorflow_text  # noqa: F401
    from PIL import Image

    out_dir = VOL / "data" / "iam" / "stage3_1_iam"
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_path = shards_dir / f"shard_{shard_idx:02d}_of_{n_shards:02d}.jsonl"
    vol.reload()

    manifest = json.loads((out_dir / "manifest.json").read_text())
    shard = [it for i, it in enumerate(manifest["items"]) if i % n_shards == shard_idx]

    done_ids = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["idx"])
    todo = [it for it in shard if it["idx"] not in done_ids]
    if not todo:
        print(f"Shard {shard_idx:02d}: already complete ({len(shard)} words)", flush=True)
        return {"shard": shard_idx, "n": len(shard), "resumed": len(done_ids), "done_now": 0}

    # Sort by text length to reduce padding/wait variance
    todo.sort(key=lambda x: len(x["text"]))

    local_dir = Path("/tmp/iam_words")
    if local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True)
    need_names = {f"{it['idx']}.jpg" for it in todo}
    with zipfile.ZipFile(out_dir / "words_jpegs.zip") as zf:
        for name in need_names:
            (local_dir / name).write_bytes(zf.read(name))

    model = tf.saved_model.load("/vol/checkpoints/sota/inksight_small_p")
    cf = model.signatures["serving_default"]

    def run_b(jpegs, prompts):
        out = cf(
            input_text=tf.constant(prompts, dtype=tf.string),
            **{"image/encoded": tf.reshape(tf.constant(jpegs, dtype=tf.string), (-1, 1))},
        )
        raw = out["output_0"].numpy()
        return [raw[i][0].decode("utf-8", errors="replace") for i in range(len(prompts))]

    t0 = time.perf_counter()
    written = 0
    buf_lines = []
    empty = fb = 0
    for b_idx, start in enumerate(range(0, len(todo), batch_size)):
        chunk = todo[start : start + batch_size]
        real_len = len(chunk)
        if real_len < batch_size:
            chunk = chunk + [chunk[-1]] * (batch_size - real_len)
        jpgs, metas, prompts = [], [], []
        for it in chunk:
            im = Image.open(local_dir / f"{it['idx']}.jpg")
            pad_im, meta = _tight_crop_and_pad_224(im)
            b = BytesIO()
            pad_im.save(b, format="JPEG", quality=95)
            jpgs.append(b.getvalue())
            metas.append(meta)
            prompts.append(f"Derender the ink: {it['text']}")
        outs = run_b(jpgs, prompts)
        for it, meta, raw_txt, jpg in zip(chunk[:real_len], metas[:real_len], outs[:real_len], jpgs[:real_len]):
            strokes = _detok(raw_txt, meta)
            used_fb = False
            if not strokes:
                strokes = _detok(run_b([jpg] * batch_size, ["Derender the ink."] * batch_size)[0], meta)
                if strokes:
                    fb += 1
                    used_fb = True
                else:
                    empty += 1
            row = {
                "idx": it["idx"],
                "writer_id": it["writer_id"],
                "split": it["split"],
                "line_id": it["line_id"],
                "word_pos": it["word_pos"],
                "text": it["text"],
                "strokes": strokes,
                "fallback": used_fb,
            }
            buf_lines.append(json.dumps(row))
        written += real_len
        if len(buf_lines) >= 256 or start + batch_size >= len(todo):
            with out_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(buf_lines) + "\n")
            buf_lines.clear()
            vol.commit()
            dt = time.perf_counter() - t0
            print(
                f"Shard {shard_idx:02d}: {len(done_ids)+written}/{len(shard)} ({written/max(dt,1e-6):.2f} w/s, dt={dt:.0f}s, empty={empty}, fb={fb})",
                flush=True,
            )

    dt = time.perf_counter() - t0
    return {"shard": shard_idx, "n": len(shard), "resumed": len(done_ids), "done_now": written, "elapsed_s": round(dt, 1), "empty": empty, "fb": fb}


@app.local_entrypoint()
def main(max_words_per_writer: int = 90, n_shards: int = 16, batch_size: int = 16):
    stats = prepare_iam_train_shards.remote(max_words_per_writer=max_words_per_writer, n_val_writers=39)
    print("Stage 3.1a IAM manifest stats:", json.dumps(stats, indent=2), flush=True)
    futs = [derender_iam_shard.spawn(i, n_shards, batch_size) for i in range(n_shards)]
    results = [f.get() for f in futs]
    out_dir = ROOT / "outputs" / "stage3_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "iam_derender_summary.json").write_text(json.dumps({"stats": stats, "shards": results}, indent=2) + "\n")
    print("Stage 3.1a COMPLETE:", json.dumps(results, indent=2))
