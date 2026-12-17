"""Stage 3.1a: Filter 16 InkSight IAM shards, CTC-align, stitch contiguous lines, verify disjointness, and build iam_r2_abs cache."""

from __future__ import annotations

import json
import random
import shutil
import time
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-stage3-1-build-cache")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

# Reuse exact cached PyTorch image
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


_G_JPG_DIR = ""
_G_VOCAB: set[str] = set()


def _filter_worker_fork(row):
    import numpy as _np
    from PIL import Image as _Img
    from handwriting.data.derender_filter import check_derender_quality as _chk

    text = str(row["text"]).strip()
    if not text or any(c not in _G_VOCAB for c in text):
        return ("oov", len(text), row["idx"], None, False)
    strokes = row["strokes"]
    n_pts = sum(len(s) for s in strokes)
    if n_pts == 0 or (n_pts >= 480 and n_pts / max(1, len(text)) > 50):
        return ("stall", len(text), row["idx"], None, False)
    arr = _np.asarray(_Img.open(Path(_G_JPG_DIR) / f"{row['idx']}.jpg").convert("RGB"))
    pts_px = _np.vstack(
        [_np.hstack([_np.asarray(s, _np.float32), _np.r_[_np.zeros(len(s) - 1), 1.0][:, None].astype(_np.float32)]) for s in strokes if s]
    )
    q = _chk(arr, pts_px, text, min_coverage=0.75, min_precision=0.90, length_ratio_bounds=(0.7, 1.5), max_strokes_per_char=3.0, radius_px=3.0)
    strict_ok = q["coverage"] >= 0.85 and q["precision"] >= 0.85 and 0.8 <= q["length_ratio"] <= 1.4 and q["strokes_per_char"] <= 2.5
    if not q["passed"]:
        return ("geom", len(text), row["idx"], q["reasons"][0] if q["reasons"] else "geom", strict_ok)
    return ("ok", len(text), row["idx"], None, strict_ok)


@app.function(image=torch_image, gpu="L40S", cpu=8, memory=24576, volumes={"/vol": vol}, timeout=1800)
def build_iam_r2_cache(
    n_shards: int = 16,
    min_words_per_writer: int = 20,
    typographic_norm: bool = True,
    space_gap: float = 1.05,
    max_chars: int = 44,
    max_train_trocr_cer: float = 0.40,
) -> tuple[dict, bytes]:
    import editdistance
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    from handwriting.data.cache import CachedStrokeDataset
    from handwriting.data.multi_corpus import (
        IAM_TYPOGRAPHIC_SPANS,
        build_extra_cache,
        ink_strokes_to_sample,
        stitch_line_samples,
    )
    from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
    from handwriting.eval.renderer import render_neutral
    from handwriting.model.conditioning import align_reference

    t0 = time.perf_counter()
    vol.reload()
    sdir = VOL / "data" / "iam" / "stage3_1_iam"
    manifest = json.loads((sdir / "manifest.json").read_text())

    # 1. Load AMR calibration writers (keep strictly OUT of IAM-val!) and verify disjointness vs IAM-test
    cal_path = VOL / "data" / "iam" / "amr_gate" / "manifest.json"
    cal_writers = set(json.loads(cal_path.read_text())["writers"]) if cal_path.exists() else set()
    test_data = torch.load("/vol/data/iam/test_word_IAM.pt", map_location="cpu", weights_only=False)
    # Note: DiffusionPen uses separate 0..338 train writer IDs and 0..160 test writer IDs, so verify by form/stem prefix!
    test_forms = {Path(str(x[3])).stem.split("-")[0] + "-" + Path(str(x[3])).stem.split("-")[1] for x in test_data}
    del test_data
    item_forms = {it["stem"].split("-")[0] + "-" + it["stem"].split("-")[1] for it in manifest["items"]}
    overlap_forms = sorted(test_forms & item_forms)
    assert not overlap_forms, f"LEAKAGE: {len(overlap_forms)} IAM forms overlap test_word_IAM.pt! {overlap_forms[:5]}"
    print(f"Verified 0 overlapping IAM forms vs test_word_IAM.pt ({len(item_forms)} vs {len(test_forms)})", flush=True)

    # Reassign any calibration writer out of val -> train (zero eval contamination)
    raw_val = set(manifest["val_writers"])
    moved_cal = sorted(raw_val & cal_writers)
    val_writers = sorted(raw_val - cal_writers)
    train_writers = sorted(set(manifest["train_writers"]) | set(moved_cal))
    assert not (set(train_writers) & set(val_writers))
    val_set = set(val_writers)
    print(f"Split: {len(train_writers)} IAM-train, {len(val_writers)} IAM-val (moved {len(moved_cal)} AMR-cal writers to train)", flush=True)

    # 2. Load all 16 InkSight shards
    rows = []
    for i in range(n_shards):
        p = sdir / "shards" / f"shard_{i:02d}_of_{n_shards:02d}.jsonl"
        assert p.exists(), f"Missing shard {p}"
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    print(f"Loaded {len(rows)} derendered IAM word rows across {n_shards} shards", flush=True)

    # Extract JPEGs to /tmp SSD for fast geometry filtering
    local_jpg = Path("/tmp/iam_s31_jpgs")
    if local_jpg.exists():
        shutil.rmtree(local_jpg)
    with zipfile.ZipFile(sdir / "words_jpegs.zip") as zf:
        zf.extractall(local_jpg)

    # Load frozen BRUSH vocab & channel stats (keep HTR on CPU until after fork()!)
    saved_htr = torch.load("/vol/checkpoints/eval/htr.pt", map_location="cpu", weights_only=True)
    vocab = CharVocab(saved_htr["tokens"][2:])
    vocab_set = set(vocab.ids.keys())
    brush_cache = CachedStrokeDataset("/vol/data/processed/cache/r2_abs")
    ref_stats = brush_cache.stats
    print(f"BRUSH r2_abs stats: w_bar={ref_stats.w_bar:.4f}, vocab={len(vocab_set)}", flush=True)

    # 3. Parallel geometry filtering across 8 CPUs (call _thin once per word; ~40s for 24.5k words!)
    import multiprocessing as mp

    global _G_JPG_DIR, _G_VOCAB
    _G_JPG_DIR = str(local_jpg)
    _G_VOCAB = vocab_set
    counts = defaultdict(int)
    len_stats = defaultdict(lambda: {"total": 0, "pass": 0})
    kept_words_by_writer = defaultdict(list)
    t_filt = time.perf_counter()
    with mp.get_context("fork").Pool(8) as pool:
        outcomes = list(pool.imap(_filter_worker_fork, rows, chunksize=64))
    print(f"Parallel geometry filtering finished in {time.perf_counter()-t_filt:.1f}s", flush=True)

    for row, (status, tlen, _, _, strict_ok) in zip(rows, outcomes):
        counts["total"] += 1
        if status == "oov":
            counts["drop_oov_or_empty"] += 1
            continue
        lbin = "len_le_4" if tlen <= 4 else ("len_5_to_8" if tlen <= 8 else "len_ge_9")
        len_stats[lbin]["total"] += 1
        if status == "stall":
            counts["drop_stall_or_empty"] += 1
            continue
        if strict_ok:
            counts["pass_strict_3px"] += 1
        if status == "geom":
            counts["drop_geom"] += 1
            continue
        wid_int = int(row["writer_id"])
        split = "val" if wid_int in val_set else "train"
        wid_str = f"iam_{wid_int:03d}"
        text = str(row["text"]).strip()
        samp = ink_strokes_to_sample(
            row["strokes"],
            text,
            wid_str,
            f"iam_w_{row['idx']}",
            source="inksight_iam",
            typographic_norm=typographic_norm,
            spans=IAM_TYPOGRAPHIC_SPANS if typographic_norm else None,
            percentiles=(2, 98),
        )
        if samp is None or len(samp.points) < 2:
            counts["drop_canon"] += 1
            continue
        samp.meta.update(
            split=split,
            line_id=row["line_id"],
            word_pos=int(row["word_pos"]),
            iam_idx=int(row["idx"]),
            writer_int=wid_int,
        )
        kept_words_by_writer[wid_int].append(samp)
        counts["pass_geom"] += 1
        len_stats[lbin]["pass"] += 1

    # 3b. Optional TrOCR legibility filter on TRAIN words ONLY (never cherry-pick val eval targets!).
    if max_train_trocr_cer is not None and max_train_trocr_cer < 1.0:
        t_ocr = time.perf_counter()
        proc = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
        trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()
        train_candidates = []
        for wid_int in sorted(kept_words_by_writer):
            if wid_int not in val_set:
                train_candidates.extend(kept_words_by_writer[wid_int])
        kept_ids = set()
        cer_vals = []
        bs = 128
        for i in range(0, len(train_candidates), bs):
            chunk = train_candidates[i : i + bs]
            imgs = [Image.fromarray(render_neutral(s.geometry, height=64, line_width=2.0, pad=6)).convert("RGB") for s in chunk]
            px = proc(images=imgs, return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
            with torch.no_grad():
                ids = trocr.generate(px, max_new_tokens=20, num_beams=1, use_cache=True)
            for s, pr in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
                gt_c = s.text.strip().strip(" .,;:'\"")
                pr_c = pr.strip().strip(" .,;:'\"")
                cer = editdistance.eval(pr_c, gt_c) / max(1, len(gt_c)) if gt_c else 0.0
                cer_vals.append(cer)
                if cer <= max_train_trocr_cer or len(gt_c) <= 1:
                    kept_ids.add(s.sample_id)
                else:
                    counts["drop_train_trocr"] += 1
        for wid_int in list(kept_words_by_writer):
            if wid_int not in val_set:
                kept_words_by_writer[wid_int] = [s for s in kept_words_by_writer[wid_int] if s.sample_id in kept_ids]
        del trocr, proc
        torch.cuda.empty_cache()
        print(
            f"TrOCR train filter (<= {max_train_trocr_cer}): kept {len(kept_ids)}/{len(train_candidates)} "
            f"({100*len(kept_ids)/max(1,len(train_candidates)):.1f}%), mean_cer={np.mean(cer_vals):.3f}, dt={time.perf_counter()-t_ocr:.1f}s",
            flush=True,
        )

    # Keep only writers with >= min_words_per_writer passing words
    surviving_train_w, surviving_val_w = [], []
    all_words = []
    for wid_int, ws in sorted(kept_words_by_writer.items()):
        if len(ws) < min_words_per_writer:
            counts["drop_sparse_writer"] += 1
            continue
        if wid_int in val_set:
            surviving_val_w.append(wid_int)
        else:
            surviving_train_w.append(wid_int)
        all_words.extend(ws)
    print(
        f"Filtered: {counts['pass_geom']}/{counts['total']} ({100*counts['pass_geom']/max(1,counts['total']):.1f}%) "
        f"[strict: {counts['pass_strict_3px']} ({100*counts['pass_strict_3px']/max(1,counts['total']):.1f}%)], "
        f"writers: {len(surviving_train_w)} train / {len(surviving_val_w)} val",
        flush=True,
    )

    # 4. Run CTC Viterbi forced alignment on every surviving word (init CUDA after fork!)
    htr = OnlineCTCHTR(vocab)
    htr.load_state_dict(saved_htr["state_dict"])
    htr.to("cuda").eval()
    t_align = time.perf_counter()
    aligned_words = []
    aligned_ok = 0
    for i, samp in enumerate(all_words):
        al = align_reference(samp, htr, confidence=0.0)
        if al.char_ids is not None:
            aligned_ok += 1
            aligned_words.append(al)
        else:
            # Uniform fallback alignment if a 2-char trace couldn't CTC-align
            counts["drop_align_fail"] += 1
        if (i + 1) % 5000 == 0 or i + 1 == len(all_words):
            print(f"  CTC aligned {i+1}/{len(all_words)} (ok={aligned_ok}, dt={time.perf_counter()-t_align:.1f}s)", flush=True)

    # 5. Stitch contiguous words per (writer, line_id) into multi-word phrases (for BOTH train & val lines!)
    by_wl = defaultdict(list)
    for samp in aligned_words:
        by_wl[(samp.writer_id, samp.meta["line_id"])].append(samp)
    stitched_train = []
    stitched_val = []
    for (wid_str, lid), ws in sorted(by_wl.items()):
        # Only stitch truly contiguous word_pos runs!
        ws_sorted = sorted(ws, key=lambda x: int(x.meta["word_pos"]))
        runs = []
        cur = [ws_sorted[0]]
        for w in ws_sorted[1:]:
            if int(w.meta["word_pos"]) == int(cur[-1].meta["word_pos"]) + 1:
                cur.append(w)
            else:
                runs.append(cur)
                cur = [w]
        runs.append(cur)
        for run in runs:
            phrases = stitch_line_samples(run, space_gap=space_gap, max_chars=max_chars)
            for ph in phrases:
                if ph.meta.get("split") == "val":
                    stitched_val.append(ph)
                else:
                    stitched_train.append(ph)
    train_words = [w for w in aligned_words if w.meta.get("split") == "train"]
    val_words = [w for w in aligned_words if w.meta.get("split") == "val"]
    print(f"Aligned train: {len(train_words)} words + {len(stitched_train)} stitched lines | val: {len(val_words)} words + {len(stitched_val)} stitched lines", flush=True)

    # 6. Build /vol/data/processed/cache/iam_r2_abs (single words + stitched lines, using BRUSH stats!)
    # Note: keep only training samples (and val words cleanly tagged 'val') in iam_r2_abs
    cache_dir = VOL / "data" / "processed" / "cache" / "iam_r2_abs"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    t_cache = time.perf_counter()
    # Filter very short words (len==1 non-alnum already dropped); pack train words + stitched train lines!
    # Also pack val words + stitched val lines so build_extra_cache preserves partitions (CachedPairs only loads train writers!)
    all_for_cache = train_words + stitched_train + val_words + stitched_val
    build_extra_cache(all_for_cache, cache_dir, reference_stats=ref_stats, eps=0.02, step=0.10, workers=6)
    print(f"Built {cache_dir} with {len(all_for_cache)} samples in {time.perf_counter()-t_cache:.1f}s", flush=True)

    # 7. Save IAM-val line-disjoint K-shot manifest (for Stage 3.1/3.2 evaluation without touching test_word_IAM.pt!)
    rng = random.Random(123)
    val_manifest = []
    val_words_by_w = defaultdict(list)
    val_lines_by_w = defaultdict(list)
    for w in val_words:
        val_words_by_w[int(w.meta["writer_int"])].append(w)
    for ph in stitched_val:
        wid_int = int(ph.writer_id.split("_")[1])
        val_lines_by_w[wid_int].append(ph)

    val_dir = VOL / "data" / "iam" / "stage3_1_val"
    if val_dir.exists():
        shutil.rmtree(val_dir)
    val_dir.mkdir(parents=True)
    for wid_int in sorted(surviving_val_w):
        lines_of_w = sorted({w.meta["line_id"] for w in val_words_by_w[wid_int]})
        rng.shuffle(lines_of_w)
        # Hold out ~30% of lines as strict target lines (zero source-word/line overlap with ref prompts!)
        n_tgt_lines = max(2, len(lines_of_w) // 3)
        tgt_line_set = set(lines_of_w[:n_tgt_lines])
        ref_ws = [w for w in val_words_by_w[wid_int] if w.meta["line_id"] not in tgt_line_set and len(w.text) >= 2]
        tgt_ws = [w for w in val_words_by_w[wid_int] if w.meta["line_id"] in tgt_line_set and len(w.text) >= 2]
        tgt_ls = [ph for ph in val_lines_by_w[wid_int] if ph.meta["line_id"] in tgt_line_set]
        rng.shuffle(ref_ws)
        rng.shuffle(tgt_ws)
        rng.shuffle(tgt_ls)
        if len(ref_ws) >= 25 and len(tgt_ws) >= 8:
            val_manifest.append(
                {
                    "writer_id": wid_int,
                    "ref_iam_idxs": [int(w.meta["iam_idx"]) for w in ref_ws[:50]],
                    "ref_texts": [w.text for w in ref_ws[:50]],
                    "tgt_word_idxs": [int(w.meta["iam_idx"]) for w in tgt_ws[:15]],
                    "tgt_word_texts": [w.text for w in tgt_ws[:15]],
                    "tgt_line_texts": [ph.text for ph in tgt_ls[:6]],
                    "tgt_line_word_ids": [ph.meta["word_ids"] for ph in tgt_ls[:6]],
                }
            )
    (val_dir / "iam_val_manifest.json").write_text(json.dumps(val_manifest, indent=2))
    # Save filtered strokes lookup for IAM-val & quick visual audit of 12 stitched lines!
    fig, axes = plt.subplots(12, 1, figsize=(10, 12))
    sample_lines = rng.sample(stitched_train, min(12, len(stitched_train)))
    for i, ph in enumerate(sample_lines):
        im = render_neutral(ph.geometry, height=64, line_width=1.6, pad=6)
        axes[i].imshow(im, cmap="gray")
        axes[i].set_title(f"{ph.writer_id} | {ph.text!r}", fontsize=8.5, loc="left")
        axes[i].axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)

    summary = {
        "counts": dict(counts),
        "typographic_norm": typographic_norm,
        "space_gap": space_gap,
        "max_chars": max_chars,
        "max_train_trocr_cer": max_train_trocr_cer,
        "len_stats": {k: dict(v) for k, v in len_stats.items()},
        "strict_yield_at_3px": round(counts["pass_strict_3px"] / max(1, counts["total"]), 4),
        "deployable_geom_yield": round(counts["pass_geom"] / max(1, counts["total"]), 4),
        "surviving_train_writers": len(surviving_train_w),
        "surviving_val_writers": len(surviving_val_w),
        "moved_cal_writers_to_train": moved_cal,
        "train_words": len(train_words),
        "train_stitched_lines": len(stitched_train),
        "val_words": len(val_words),
        "val_stitched_lines": len(stitched_val),
        "val_manifest_writers": len(val_manifest),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (sdir / "cache_build_summary.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    print("IAM cache build complete:", json.dumps(summary, indent=2), flush=True)
    return summary, buf.getvalue()


@app.local_entrypoint()
def main():
    summary, png = build_iam_r2_cache.remote(n_shards=16, min_words_per_writer=20)
    out = ROOT / "outputs" / "stage3_1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "stitched_lines_preview.png").write_bytes(png)
    print("Saved cache_build_summary.json and stitched_lines_preview.png")
