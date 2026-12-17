"""Stage 3.1b: Prepare English CVL word shards (280 train writers, ~70 words/writer in complete lines), derender via InkSight-Small-p, and build cvl_r2_abs cache."""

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

app = modal.App("handwriting-stage3-1b-cvl")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

# Exact cached TF 2.17 InkSight image (copied verbatim from modal_stage3_1_derender.py for 0s rebuild)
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

prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "pillow", "numpy")
)

# Exact cached PyTorch image (copied verbatim from modal_stage3_1_build_cache.py for 0s rebuild)
torch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "huggingface_hub",
        "pillow",
        "numpy",
        "scipy",
        "scikit-image",
        "scikit-learn",
        "tqdm",
        "transformers>=4.44,<4.50",
        "diffusers>=0.30,<0.33",
        "timm",
        "einops",
        "accelerate",
        "sentencepiece",
        "torchmetrics",
        "editdistance",
        "pandas",
        "matplotlib",
        "msgpack",
        "opencv-python-headless",
        "tiktoken",
        "protobuf",
        "gdown",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/koninik/DiffusionPen.git /opt/DiffusionPen",
        "git clone --depth 1 https://github.com/aimagelab/HWD.git /opt/HWD && pip install --no-deps /opt/HWD",
    )
    .pip_install("six", "gudhi", "lpips")
    .run_commands('python -c \'from hwd.datasets import FolderDataset; from hwd.scores import HWDScore, CERScore, BFIDScore; print("HWD OK")\'')
    .pip_install("pymupdf", "svgwrite", "pyyaml")
    .pip_install("omegaconf")
    .env(
        {
            "HF_HOME": "/vol/cache/hf",
            "TORCH_HOME": "/vol/cache/torch",
            "PYTHONPATH": "/app/src:/app/scripts",
            "MPLBACKEND": "Agg",
        }
    )
    .add_local_dir(ROOT / "src", "/app/src", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "scripts", "/app/scripts", ignore=["**/__pycache__/**"])
)

_TOKEN_RE = re.compile(r"<ink_token_(\d+)>")
_GERMAN_STOPWORDS = frozenset({"und", "der", "die", "das", "ist", "ein", "eine", "nicht", "ich", "mit", "sich", "den", "von", "zu", "auf", "für", "wird", "auch", "noch", "aber", "als"})


@app.function(image=prep_image, cpu=4, memory=12288, volumes={"/vol": vol}, timeout=1200)
def prepare_cvl_shards(max_words_per_writer: int = 70, n_heldout_writers: int = 30) -> dict:
    """Extract English CVL word crops (resized to height=64 RGB JPEGs) in complete contiguous lines."""
    import numpy as np
    from PIL import Image

    vol.reload()
    out_dir = VOL / "data" / "cvl" / "stage3_1b_cvl"
    mpath = out_dir / "manifest.json"
    zpath = out_dir / "words_jpegs.zip"
    if mpath.exists() and zpath.exists():
        m = json.loads(mpath.read_text())
        print(f"Reusing cached CVL manifest: {m['stats']}", flush=True)
        return m["stats"]

    src_zip = VOL / "data" / "cvl" / "cvl-database-1-1.zip"
    assert src_zip.exists(), f"Missing {src_zip}"
    # Copy zip to local SSD for fast random entry reads (avoid Modal FUSE latency!)
    tmp_zip = Path("/tmp/cvl-database-1-1.zip")
    t0 = time.perf_counter()
    if not tmp_zip.exists() or tmp_zip.stat().st_size != src_zip.stat().st_size:
        shutil.copy2(src_zip, tmp_zip)
        print(f"Copied {src_zip.stat().st_size/1e6:.1f} MB zip to /tmp in {time.perf_counter()-t0:.1f}s", flush=True)

    # First pass: parse filenames & inspect text_ids
    entries_by_text: dict[str, list[str]] = defaultdict(list)
    by_writer_line: dict[tuple[str, str], dict[str, list[tuple[int, str, str, str]]]] = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(tmp_zip) as zf:
        for name in zf.namelist():
            if "/words/" not in name or not name.lower().endswith(".tif") or name.endswith("/"):
                continue
            parts_path = name.split("/")
            # cvl-database-1-1/<split>/words/<wid>/<wid>-<tid>-<line>-<wpos>-<transcript>.tif
            if len(parts_path) < 5:
                continue
            cvl_split = parts_path[1]  # trainset or testset
            stem = Path(name).stem
            sp = stem.split("-", 4)
            if len(sp) != 5 or not (sp[2].isdigit() and sp[3].isdigit()):
                continue
            wid, tid, lidx, wpos, transcript = sp
            transcript = transcript.strip()
            if not transcript or len(transcript) > 24:
                continue
            if len(entries_by_text[tid]) < 100:
                entries_by_text[tid].append(transcript)
            by_writer_line[(cvl_split, wid)][f"{wid}-{tid}-{int(lidx):02d}"].append((int(wpos), name, transcript, tid))

        # Auto-detect & exclude German text IDs (CVL text 6 is German "Mailüfterl")
        english_tids = set()
        for tid, ws in sorted(entries_by_text.items()):
            de_hits = sum(1 for w in ws if w.lower() in _GERMAN_STOPWORDS)
            non_ascii = sum(1 for w in ws if any(ord(c) > 126 or ord(c) < 32 for c in w))
            is_en = tid != "6" and de_hits < 6 and non_ascii < 3
            print(f"  CVL text_id={tid}: sample={ws[:10]} de_hits={de_hits} non_ascii={non_ascii} -> {'EN' if is_en else 'SKIP'}", flush=True)
            if is_en:
                english_tids.add(tid)

        # Split writers: keep all trainset writers (27) in train; hold out n_heldout_writers from testset for optional OOD eval
        train_writers = sorted(w for sp, w in by_writer_line if sp == "trainset")
        test_pool = sorted(w for sp, w in by_writer_line if sp == "testset")
        rng = random.Random(42)
        shuffled = list(test_pool)
        rng.shuffle(shuffled)
        heldout_writers = sorted(shuffled[:n_heldout_writers])
        heldout_set = set(heldout_writers)
        all_train_keys = [(sp, w) for sp, w in sorted(by_writer_line) if w not in heldout_set]

        selected = []
        idx = 0
        for sp, wid in all_train_keys:
            lines = []
            for lid, words in by_writer_line[(sp, wid)].items():
                tid = words[0][3]
                if tid not in english_tids:
                    continue
                ws_sorted = sorted(words, key=lambda x: x[0])
                clean_ws = [
                    (wp, nm, tr, t)
                    for wp, nm, tr, t in ws_sorted
                    if all(32 <= ord(c) <= 126 for c in tr) and any(c.isalnum() for c in tr)
                ]
                if len(clean_ws) >= 2:
                    lines.append((lid, clean_ws))
            rng.shuffle(lines)
            count = 0
            for lid, ws_sorted in lines:
                if count >= max_words_per_writer:
                    break
                for wp, nm, tr, tid in ws_sorted:
                    selected.append(
                        {
                            "idx": idx,
                            "writer_id": wid,
                            "cvl_split": sp,
                            "text_id": tid,
                            "line_id": lid,
                            "word_pos": wp,
                            "zip_name": nm,
                            "text": tr,
                        }
                    )
                    idx += 1
                    count += 1

        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_out_zip = Path("/tmp/cvl_words_jpegs.zip")
        t_pack = time.perf_counter()
        bad_imgs = 0
        kept_selected = []
        heights_sample = []
        with zipfile.ZipFile(tmp_out_zip, "w", compression=zipfile.ZIP_STORED) as out_zf:
            for it in selected:
                try:
                    raw = zf.read(it["zip_name"])
                    im = Image.open(BytesIO(raw)).convert("RGB")
                except Exception:
                    bad_imgs += 1
                    continue
                ow, oh = im.size
                if ow < 4 or oh < 4:
                    bad_imgs += 1
                    continue
                it["orig_w"], it["orig_h"] = ow, oh
                if len(heights_sample) < 20:
                    heights_sample.append((it["text"], ow, oh))
                # Tight-crop background using ink threshold < 230, then resize to height=64 preserving aspect ratio
                arr = np.asarray(im)
                mask = arr.min(axis=2) < 225
                if mask.any():
                    ys, xs = np.nonzero(mask)
                    x0, x1 = max(0, int(xs.min()) - 2), min(ow, int(xs.max()) + 3)
                    y0, y1 = max(0, int(ys.min()) - 2), min(oh, int(ys.max()) + 3)
                    im = im.crop((x0, y0, x1, y1))
                cw, ch = im.size
                nw = max(4, min(512, int(round(cw * (64.0 / max(1, ch))))))
                im64 = im.resize((nw, 64), Image.Resampling.LANCZOS)
                buf = BytesIO()
                im64.save(buf, format="JPEG", quality=95)
                out_zf.writestr(f"{it['idx']}.jpg", buf.getvalue())
                kept_selected.append(it)
        shutil.copy2(tmp_out_zip, zpath)

    print(f"Packed {len(kept_selected)} CVL word JPEGs (bad={bad_imgs}) in {time.perf_counter()-t_pack:.1f}s", flush=True)
    print(f"Sample orig (text, w, h): {heights_sample[:10]}", flush=True)
    used_writers = sorted({x["writer_id"] for x in kept_selected})
    split_hash = hashlib.sha256(json.dumps({"train": used_writers, "heldout": heldout_writers}).encode()).hexdigest()
    stats = {
        "n_train_writers": len(used_writers),
        "n_heldout_writers": len(heldout_writers),
        "english_text_ids": sorted(english_tids),
        "n_words_total": len(kept_selected),
        "n_unique_lines": len({(x["writer_id"], x["line_id"]) for x in kept_selected}),
        "bad_imgs": bad_imgs,
        "max_words_per_writer": max_words_per_writer,
        "split_hash": split_hash,
    }
    manifest = {"train_writers": used_writers, "heldout_writers": heldout_writers, "stats": stats, "items": kept_selected}
    mpath.write_text(json.dumps(manifest))
    vol.commit()
    print(f"Saved CVL manifest & zip ({zpath.stat().st_size/1e6:.1f} MB): {stats}", flush=True)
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


@app.function(image=inksight_image, gpu="L40S", volumes={"/vol": vol}, timeout=3600, max_containers=9)
def derender_cvl_shard(shard_idx: int, n_shards: int, batch_size: int = 16) -> dict:
    """Resumable InkSight-Small-p worker (capped at 9 concurrent L40S to keep 1 slot for training)."""
    import tensorflow as tf
    import tensorflow_text  # noqa: F401
    from PIL import Image

    out_dir = VOL / "data" / "cvl" / "stage3_1b_cvl"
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
        print(f"CVL Shard {shard_idx:02d}: already complete ({len(shard)} words)", flush=True)
        return {"shard": shard_idx, "n": len(shard), "resumed": len(done_ids), "done_now": 0}

    todo.sort(key=lambda x: len(x["text"]))
    local_dir = Path("/tmp/cvl_words")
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
    written = empty = fb = 0
    buf_lines = []
    for start in range(0, len(todo), batch_size):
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
            buf_lines.append(
                json.dumps(
                    {
                        "idx": it["idx"],
                        "writer_id": it["writer_id"],
                        "line_id": it["line_id"],
                        "word_pos": it["word_pos"],
                        "text": it["text"],
                        "strokes": strokes,
                        "fallback": used_fb,
                    }
                )
            )
        written += real_len
        if len(buf_lines) >= 256 or start + batch_size >= len(todo):
            with out_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(buf_lines) + "\n")
            buf_lines.clear()
            vol.commit()
            dt = time.perf_counter() - t0
            print(
                f"CVL Shard {shard_idx:02d}: {len(done_ids)+written}/{len(shard)} ({written/max(dt,1e-6):.2f} w/s, dt={dt:.0f}s, empty={empty}, fb={fb})",
                flush=True,
            )

    dt = time.perf_counter() - t0
    return {"shard": shard_idx, "n": len(shard), "resumed": len(done_ids), "done_now": written, "elapsed_s": round(dt, 1), "empty": empty, "fb": fb}


_G_JPG_DIR = ""
_G_VOCAB: set[str] = set()


def _filter_worker_fork(row):
    import numpy as _np
    from PIL import Image as _Img
    from handwriting.data.derender_filter import check_derender_quality as _chk

    text = str(row["text"]).strip()
    if not text or any(c not in _G_VOCAB for c in text):
        return ("oov", len(text), False)
    strokes = row["strokes"]
    n_pts = sum(len(s) for s in strokes)
    if n_pts == 0 or (n_pts >= 480 and n_pts / max(1, len(text)) > 50):
        return ("stall", len(text), False)
    arr = _np.asarray(_Img.open(Path(_G_JPG_DIR) / f"{row['idx']}.jpg").convert("RGB"))
    pts_px = _np.vstack(
        [_np.hstack([_np.asarray(s, _np.float32), _np.r_[_np.zeros(len(s) - 1), 1.0][:, None].astype(_np.float32)]) for s in strokes if s]
    )
    q = _chk(arr, pts_px, text, min_coverage=0.75, min_precision=0.90, length_ratio_bounds=(0.7, 1.5), max_strokes_per_char=3.0, radius_px=3.0)
    strict_ok = q["coverage"] >= 0.85 and q["precision"] >= 0.85 and 0.8 <= q["length_ratio"] <= 1.4 and q["strokes_per_char"] <= 2.5
    if not q["passed"]:
        return ("geom", len(text), strict_ok)
    return ("ok", len(text), strict_ok)


@app.function(image=torch_image, gpu="L40S", cpu=8, memory=24576, volumes={"/vol": vol}, timeout=1800)
def build_cvl_r2_cache(n_shards: int = 16, min_words_per_writer: int = 20, max_trocr_cer: float = 0.40) -> tuple[dict, bytes]:
    import multiprocessing as mp
    import editdistance
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    from handwriting.data.cache import CachedStrokeDataset
    from handwriting.data.multi_corpus import IAM_TYPOGRAPHIC_SPANS, build_extra_cache, ink_strokes_to_sample, stitch_line_samples
    from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
    from handwriting.eval.renderer import render_neutral
    from handwriting.model.conditioning import align_reference

    t0 = time.perf_counter()
    vol.reload()
    sdir = VOL / "data" / "cvl" / "stage3_1b_cvl"
    rows = []
    for i in range(n_shards):
        p = sdir / "shards" / f"shard_{i:02d}_of_{n_shards:02d}.jsonl"
        assert p.exists(), f"Missing {p}"
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    print(f"Loaded {len(rows)} CVL derendered word rows", flush=True)

    local_jpg = Path("/tmp/cvl_s31b_jpgs")
    if local_jpg.exists():
        shutil.rmtree(local_jpg)
    with zipfile.ZipFile(sdir / "words_jpegs.zip") as zf:
        zf.extractall(local_jpg)

    saved_htr = torch.load("/vol/checkpoints/eval/htr.pt", map_location="cpu", weights_only=True)
    vocab = CharVocab(saved_htr["tokens"][2:])
    ref_stats = CachedStrokeDataset("/vol/data/processed/cache/r2_abs").stats

    global _G_JPG_DIR, _G_VOCAB
    _G_JPG_DIR = str(local_jpg)
    _G_VOCAB = set(vocab.ids.keys())
    with mp.get_context("fork").Pool(8) as pool:
        outcomes = list(pool.imap(_filter_worker_fork, rows, chunksize=64))

    counts = defaultdict(int)
    by_writer = defaultdict(list)
    for row, (status, _, strict_ok) in zip(rows, outcomes):
        counts["total"] += 1
        if status == "oov":
            counts["drop_oov"] += 1
            continue
        if status == "stall":
            counts["drop_stall"] += 1
            continue
        if strict_ok:
            counts["pass_strict_3px"] += 1
        if status == "geom":
            counts["drop_geom"] += 1
            continue
        wid = f"cvl_{str(row['writer_id']).zfill(4)}"
        text = str(row["text"]).strip()
        samp = ink_strokes_to_sample(
            row["strokes"],
            text,
            wid,
            f"cvl_w_{row['idx']}",
            source="inksight_cvl",
            typographic_norm=True,
            spans=IAM_TYPOGRAPHIC_SPANS,
            percentiles=(2, 98),
        )
        if samp is None or len(samp.points) < 2:
            counts["drop_canon"] += 1
            continue
        samp.meta.update(split="train", line_id=row["line_id"], word_pos=int(row["word_pos"]), cvl_idx=int(row["idx"]))
        by_writer[wid].append(samp)
        counts["pass_geom"] += 1

    # TrOCR legibility filter
    if max_trocr_cer < 1.0:
        proc = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
        trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()
        cands = [s for ws in by_writer.values() for s in ws]
        kept_ids = set()
        for i in range(0, len(cands), 128):
            chunk = cands[i : i + 128]
            imgs = [Image.fromarray(render_neutral(s.geometry, height=64, line_width=2.0, pad=6)).convert("RGB") for s in chunk]
            px = proc(images=imgs, return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
            with torch.no_grad():
                ids = trocr.generate(px, max_new_tokens=20, num_beams=1, use_cache=True)
            for s, pr in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
                gt_c = s.text.strip().strip(" .,;:'\"")
                pr_c = pr.strip().strip(" .,;:'\"")
                cer = editdistance.eval(pr_c, gt_c) / max(1, len(gt_c)) if gt_c else 0.0
                if cer <= max_trocr_cer or len(gt_c) <= 1:
                    kept_ids.add(s.sample_id)
                else:
                    counts["drop_trocr"] += 1
        for wid in list(by_writer):
            by_writer[wid] = [s for s in by_writer[wid] if s.sample_id in kept_ids]
        del trocr, proc
        torch.cuda.empty_cache()

    all_words = []
    surviving = []
    for wid, ws in sorted(by_writer.items()):
        if len(ws) < min_words_per_writer:
            counts["drop_sparse_writer"] += 1
            continue
        surviving.append(wid)
        all_words.extend(ws)

    htr = OnlineCTCHTR(vocab)
    htr.load_state_dict(saved_htr["state_dict"])
    htr.to("cuda").eval()
    aligned = []
    for i, samp in enumerate(all_words):
        al = align_reference(samp, htr, confidence=0.0)
        if al.char_ids is not None:
            aligned.append(al)
        else:
            counts["drop_align"] += 1
        if (i + 1) % 5000 == 0 or i + 1 == len(all_words):
            print(f"  CVL CTC aligned {i+1}/{len(all_words)}", flush=True)

    by_wl = defaultdict(list)
    for s in aligned:
        by_wl[(s.writer_id, s.meta["line_id"])].append(s)
    stitched = []
    for (_, _), ws in sorted(by_wl.items()):
        ws_s = sorted(ws, key=lambda x: int(x.meta["word_pos"]))
        cur = [ws_s[0]]
        for w in ws_s[1:]:
            if int(w.meta["word_pos"]) == int(cur[-1].meta["word_pos"]) + 1:
                cur.append(w)
            else:
                stitched.extend(stitch_line_samples(cur, space_gap=1.05, max_chars=44))
                cur = [w]
        stitched.extend(stitch_line_samples(cur, space_gap=1.05, max_chars=44))

    cache_dir = VOL / "data" / "processed" / "cache" / "cvl_r2_abs"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    build_extra_cache(aligned + stitched, cache_dir, reference_stats=ref_stats, eps=0.02, step=0.10, workers=6)

    rng = random.Random(7)
    fig, axes = plt.subplots(12, 1, figsize=(10, 12))
    for i, ph in enumerate(rng.sample(stitched, min(12, len(stitched)))):
        axes[i].imshow(render_neutral(ph.geometry, height=64, line_width=1.6, pad=6), cmap="gray")
        axes[i].set_title(f"{ph.writer_id} | {ph.text!r}", fontsize=8.5, loc="left")
        axes[i].axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)

    summary = {
        "counts": dict(counts),
        "deployable_geom_yield": round(counts["pass_geom"] / max(1, counts["total"]), 4),
        "surviving_train_writers": len(surviving),
        "train_words": len(aligned),
        "train_stitched_lines": len(stitched),
        "total_samples": len(aligned) + len(stitched),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (sdir / "cache_build_summary.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    print("CVL cache build complete:", json.dumps(summary, indent=2), flush=True)
    return summary, buf.getvalue()


@app.local_entrypoint()
def main(max_words_per_writer: int = 70, n_shards: int = 16, batch_size: int = 16, skip_build: bool = False):
    stats = prepare_cvl_shards.remote(max_words_per_writer=max_words_per_writer, n_heldout_writers=30)
    print("CVL prep stats:", json.dumps(stats, indent=2), flush=True)
    futs = [derender_cvl_shard.spawn(i, n_shards, batch_size) for i in range(n_shards)]
    shard_res = [f.get() for f in futs]
    out_dir = ROOT / "outputs" / "stage3_1b"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cvl_derender_summary.json").write_text(json.dumps({"stats": stats, "shards": shard_res}, indent=2) + "\n")
    print("CVL derendering COMPLETE:", json.dumps(shard_res, indent=2), flush=True)
    if not skip_build:
        summary, png = build_cvl_r2_cache.remote(n_shards=n_shards, min_words_per_writer=20, max_trocr_cer=0.40)
        (out_dir / "cache_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out_dir / "cvl_stitched_lines_preview.png").write_bytes(png)
        print("Saved CVL cache_build_summary.json and cvl_stitched_lines_preview.png")
