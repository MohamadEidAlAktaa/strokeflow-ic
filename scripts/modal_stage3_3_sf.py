"""Stage 3.3 Confirmatory Evaluation for StrokeFlow-IC on fresh49 words, official aimagelab/HWD iam_lines,
1,000x paired writer-level bootstrap 95% CIs, and 300-dpi publication figures.

Strict hygiene:
- NEVER read gt_text when constructing style references; refs use strictly trocr_text (ZERO GT fallback).
- Zero skipped prompts: 490/490 words and 355/355 lines scored; stalled InkSight refs fall back deterministically
  to SkeletonTrajectoryDerenderer (then nearest valid ref in pool for K>=2), with exact fallback counts logged.
- Reuses exact scorers, galleries, and .pt cache schema from modal_stage3_3_bench.py.
- Do NOT run until Stage 3.2 finishes and the champion checkpoint + (cfg_text, cfg_style) + LoRA config are locked on IAM-val!
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")
KS = [1, 5, 15, 25, 50]
SEEDS = [42, 100, 2026]
SHOWCASE_WRITER_COUNT = 10

app = modal.App("handwriting-stage3-3-sf")
vol = modal.Volume.from_name("handwriting-research-vol")

# Exact cached PyTorch + HWD image (identical to modal_stage3_3_bench.py for 0s layer hit)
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


def _manifest_full_hash(manifest: dict, selected_lines: list[dict] | None = None) -> str:
    """Deterministic SHA-256 over ordered writers, refs (with trocr_text), gallery, targets, and optional lines."""
    h = hashlib.sha256()
    payload = {
        "writers": manifest["writers"],
        "refs": [(int(r["idx"]), int(r["writer_id"]), str(r.get("trocr_text", ""))) for r in manifest["refs"]],
        "gallery": [(int(g["idx"]), int(g["writer_id"]), str(g["gt_text"])) for g in manifest["gallery"]],
        "targets": [(int(t["idx"]), int(t["writer_id"]), str(t["gt_text"])) for t in manifest["targets"]],
    }
    if selected_lines is not None:
        payload["lines"] = [(int(it["writer_id"]), str(it["stem"]), str(it["gt_text"])) for it in selected_lines]
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _ckpt_identity(ckpt_path: str) -> dict:
    p = Path(ckpt_path)
    st = p.stat()
    return {"path": str(p), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _run_fingerprint(meta: dict) -> str:
    return hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def _hwd_patch_stats(imgs, hwd_m):
    """Extract both per-image mean VGG-16 features and exact (patch_sum, patch_count) matching official HWDScore."""
    import torch
    from PIL import Image

    means, psums, pcnts = [], [], []
    with torch.no_grad():
        for im in imgs:
            rgb = im.convert("RGB")
            if rgb.width < 4 or rgb.height < 4:
                rgb = Image.new("RGB", (max(32, rgb.width), max(32, rgb.height)), (255, 255, 255))
            x = hwd_m.transforms(rgb).unsqueeze(0).to("cuda")
            if x.shape[-1] < 32:
                x = torch.nn.functional.pad(x, (0, 32 - x.shape[-1]), value=1.0)
            feat = hwd_m.backbone.model(x)[0].float().cpu()  # (T_patches, 512)
            means.append(feat.mean(dim=0))
            psums.append(feat.sum(dim=0))
            pcnts.append(int(feat.shape[0]))
    return torch.stack(means, dim=0), torch.stack(psums, dim=0), torch.tensor(pcnts, dtype=torch.long)


def _skeleton_fallback_strokes(pil_img, max_pts_total: int = 360):
    """Deterministic skeleton centerline fallback strictly within the single given image."""
    import numpy as np
    from PIL import Image
    from handwriting.eval.amr import _otsu_threshold
    from handwriting.ingest.photo_derender import _binarize, _rgb, skeleton_strokes

    rgb = _rgb(pil_img)
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
    mask = _binarize(rgb)
    if mask.sum() < 2 and float(gray.max() - gray.min()) >= 5.0:
        # Adaptive local-contrast threshold can drop tiny/low-contrast IAM crops; fall back to Otsu, then dark percentile.
        thr = _otsu_threshold(gray.astype(np.uint8))
        mask = gray < thr
        if mask.sum() < 2:
            mask = gray <= float(np.percentile(gray, 15))
    if mask.sum() < 2:
        return []
    raw = [np.asarray(s[:, :2], dtype=np.float32) for s in skeleton_strokes(mask) if len(s) >= 2]
    if not raw:
        ys, xs = np.nonzero(mask)
        if len(xs) >= 2:
            order = np.argsort(xs, kind="stable")
            stride = max(1, len(order) // 80)
            sel = order[::stride]
            if len(sel) < 2:
                sel = order[[0, -1]]
            raw = [np.column_stack([xs[sel], ys[sel]]).astype(np.float32)]
        else:
            return []
    total = sum(len(s) for s in raw)
    if total > max_pts_total:
        stride = max(2, math.ceil(total / max_pts_total))
        raw = [s[::stride] if len(s) > stride else s[[0, -1]] for s in raw]
    # Hard-cap even if hundreds of 2-point fragments exist, keeping longest strokes first so sum(len) <= 400 < 480.
    if sum(len(s) for s in raw) > 400:
        raw.sort(key=len, reverse=True)
        capped, acc = [], 0
        for s in raw:
            if acc + len(s) > 400 and capped:
                break
            capped.append(s)
            acc += len(s)
        raw = capped
    # Sort strokes roughly left-to-right by starting x
    raw.sort(key=lambda s: float(s[:, 0].min()))
    return raw


def _build_fresh49_ref_pool(manifest, jpegs, strokes, model_stats, vocab, htr_path: str = "/vol/checkpoints/eval/htr.pt"):
    """Build image-only CachedStroke objects for all 2,450 fresh49 refs using STRICTLY trocr_text (ZERO gt_text!)."""
    import numpy as np
    import torch
    from PIL import Image
    from handwriting.data.cache import fit_stroke
    from handwriting.data.multi_corpus import IAM_TYPOGRAPHIC_SPANS, ink_strokes_to_sample
    from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
    from handwriting.model.conditioning import align_reference

    saved_htr = torch.load(htr_path, map_location="cpu", weights_only=True)
    htr_vocab = CharVocab(saved_htr["tokens"][2:])
    htr = OnlineCTCHTR(htr_vocab)
    htr.load_state_dict(saved_htr["state_dict"])
    htr.to("cuda").eval()
    vocab_set = set(vocab.ids.keys())

    # Explicitly strip gt_text from ref dicts to guarantee zero leakage by construction
    safe_refs = [
        {"idx": int(r["idx"]), "writer_id": int(r["writer_id"]), "trocr_text": str(r.get("trocr_text", ""))}
        for r in manifest["refs"]
    ]
    assert all("gt_text" not in r for r in safe_refs)

    ref_cache = {}
    ref_is_fallback = {}
    stats = defaultdict(int)
    t0 = time.perf_counter()
    for r in safe_refs:
        idx = r["idx"]
        wid_str = f"iam_t_{r['writer_id']:04d}"
        raw_txt = r["trocr_text"].strip()
        oov = sum(1 for c in raw_txt if c not in vocab_set)
        stats["oov_chars_stripped"] += oov
        clean_txt = "".join(c for c in raw_txt if c in vocab_set).strip()
        if not clean_txt:
            stats["empty_after_oov"] += 1

        sr = strokes.get(idx)
        samp = (
            ink_strokes_to_sample(
                sr["strokes"],
                clean_txt,
                wid_str,
                f"f49_r_{idx}",
                source="inksight_f49",
                typographic_norm=True,
                spans=IAM_TYPOGRAPHIC_SPANS,
                percentiles=(2, 98),
            )
            if (sr and sr.get("strokes"))
            else None
        )
        used_fb = False
        if samp is None or len(samp.points) < 2:
            pil_im = Image.open(BytesIO(jpegs[idx])).convert("RGB")
            sk = _skeleton_fallback_strokes(pil_im, max_pts_total=320)
            if sk:
                # Bypass stall cap if skeleton is still slightly long for a 1-char word by capping at 400 pts
                samp = ink_strokes_to_sample(
                    sk,
                    clean_txt,
                    wid_str,
                    f"f49_r_{idx}",
                    source="skeleton_fb",
                    typographic_norm=True,
                    spans=IAM_TYPOGRAPHIC_SPANS,
                    percentiles=(2, 98),
                )
            used_fb = True
            if samp is not None and len(samp.points) >= 2:
                stats["skeleton_fallbacks"] += 1
            else:
                stats["skeleton_failed"] += 1
                ref_cache[idx] = None
                ref_is_fallback[idx] = True
                continue

        # CTC-align against trocr_text only (if empty or OOV for HTR, align_reference leaves char_ids=None)
        al = align_reference(samp, htr, confidence=0.0) if clean_txt else samp
        if al.char_ids is not None:
            stats["ctc_aligned_ok"] += 1
        else:
            stats["ctc_unaligned"] += 1

        try:
            cs = fit_stroke(al, "r2_abs", model_stats.w_bar, step=0.10, eps=0.02)
            if len(cs.pen) < 1:
                raise ValueError("empty pen")
            ref_cache[idx] = cs
            ref_is_fallback[idx] = used_fb
            stats["built_ok"] += 1
        except Exception:
            stats["fit_failed"] += 1
            ref_cache[idx] = None
            ref_is_fallback[idx] = True

    del htr
    torch.cuda.empty_cache()
    stats["total_refs"] = len(safe_refs)
    stats["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(f"[ref_pool] Built image-only fresh49 ref pool: {dict(stats)}", flush=True)
    return ref_cache, ref_is_fallback, dict(stats)


def _get_writer_pool(r_idxs, ref_cache, ref_is_fallback):
    """Return (pool, n_pool_missing, n_skeleton_fb, lora_pool)."""
    pool = []
    lora_pool = []
    n_missing = 0
    n_fb = 0
    for i in r_idxs:
        cs = ref_cache.get(i)
        if cs is None:
            n_missing += 1
            continue
        is_fb = ref_is_fallback.get(i, False)
        if is_fb:
            n_fb += 1
        pool.append(cs)
        if not is_fb and cs.text.strip():
            lora_pool.append(cs)
    return pool, n_missing, n_fb, lora_pool


def _concat_geometries_horizontal(geoms, space_gap: float = 1.05):
    """Concatenate y-up (N, 3) [x, y, lift] geometries along shared canonical baseline y=0.
    Returns (geom_or_None, n_empty_segments)."""
    import numpy as np

    parts = []
    n_empty = 0
    cur_max_x = None
    for g in geoms:
        if g is None or len(g) == 0:
            n_empty += 1
            continue
        p = np.asarray(g, dtype=np.float32).copy()
        if not np.isfinite(p[:, :2]).all():
            n_empty += 1
            continue
        if cur_max_x is not None:
            p[:, 0] += cur_max_x + space_gap - float(p[:, 0].min())
        else:
            p[:, 0] -= float(p[:, 0].min())
        p[-1, 2] = 1.0
        cur_max_x = float(p[:, 0].max())
        parts.append(p)
    if not parts:
        return None, n_empty
    return np.concatenate(parts, axis=0), n_empty


def _split_line_text(text: str, max_chars: int = 44) -> list[str]:
    """Recursively split a line at the whitespace nearest the midpoint until each chunk <= max_chars."""
    t = " ".join(text.strip().split())
    if not t:
        return [""]
    if len(t) <= max_chars:
        return [t]
    mid = len(t) // 2
    spaces = [i for i, ch in enumerate(t) if ch == " "]
    if spaces:
        cut = min(spaces, key=lambda i: (abs(i - mid), i))
        left, right = t[:cut].strip(), t[cut + 1 :].strip()
        if left and right:
            return _split_line_text(left, max_chars) + _split_line_text(right, max_chars)
    return _split_line_text(t[:mid], max_chars) + _split_line_text(t[mid:], max_chars)


def _render_pair(geom, prof, seed: int, pad_amr: int = 2, pad_neu: int = 4):
    """Render both AMR-0.72 and raw-neutral PNGs from the exact same trajectory."""
    from PIL import Image
    from handwriting.eval.amr import render_amr
    from handwriting.eval.renderer import render_neutral

    if geom is None or len(geom) < 2 or not __import__("numpy").isfinite(geom[:, :2]).all() or float(__import__("numpy").ptp(geom[:, :2])) < 1e-6:
        blank = Image.new("RGB", (32, 64), (255, 255, 255))
        return blank, blank, True
    amr_im = Image.fromarray(render_amr(geom, prof, height=64, pad=pad_amr, supersample=4, seed=seed))
    neu_im = Image.fromarray(render_neutral(geom, height=64, line_width=1.8, pad=pad_neu)).convert("RGB")
    return amr_im, neu_im, False


@app.function(image=torch_image, gpu="L40S", cpu=4, memory=16384, volumes={"/vol": vol}, timeout=7200)
def run_sf_words_seed(
    label: str,
    ckpt_path: str,
    seed: int,
    *,
    ks: list[int] = KS,
    cfg_text: float = 1.5,
    cfg_style: float = 2.5,
    nfe: int = 40,
    solver: str = "euler",
    max_refs: int = 0,
    nib_scale: float = 0.72,
    run_lora_ks: list[int] = [],
    lora_targets: list[str] = ["ref_kv", "proj"],
    lora_rank: int = 8,
    lora_steps: int = 100,
    lora_lr: float = 3e-4,
    lora_anchor: float = 0.5,
    lora_prior: float = 0.05,
    save_samples: bool = True,
    write_gallery: bool = False,
) -> dict:
    """Evaluate one seed of a StrokeFlow-IC checkpoint on fresh49 words across K, both neutral and AMR-0.72, ICL and optional LoRA."""
    import numpy as np
    import torch
    from PIL import Image

    from handwriting.eval.amr import estimate_amr_profile
    from handwriting.model.lora_tta import adapt_writer_lora
    from handwriting.model.retrieval import select_char_rag_refs
    import synthesize_from_sample as synth
    from modal_stage3_3_bench import (
        _load_common_scorers,
        _load_fresh49_and_strokes,
        _score_word_records,
        _setup_real_and_galleries,
    )

    vol.reload()
    fdir, manifest, jpegs, strokes = _load_fresh49_and_strokes()
    cdir = fdir / "eval_cache"
    sdir = fdir / "samples" / label
    ceil_meta = json.loads((fdir / "ceilings_and_lines.json").read_text())
    real_cer = float(ceil_meta["real_cer"])
    real_cer_s = float(ceil_meta["real_cer_strip"])
    writers = manifest["writers"]
    showcase_writers = set(writers[:SHOWCASE_WRITER_COUNT])
    tgt_lookup = {t["idx"]: t for t in manifest["targets"]}

    model, _ = synth.load_generator(Path(ckpt_path), "cuda")
    max_ref_len = getattr(model, "max_ref_len", 1024)
    eff_max_refs = max_refs if max_refs > 0 else (15 if max_ref_len >= 1024 else 10)
    sampling = dict(solver=solver, nfe=nfe, cfg_text=cfg_text, cfg_style=cfg_style, style_cfg_interval=None, decode_guardrails=False)
    vocab_set = set(model.vocab.ids.keys())
    m_hash = _manifest_full_hash(manifest)
    ckpt_id = _ckpt_identity(ckpt_path)

    def _expected_fp(k: int, use_lora: bool, rend: str) -> str:
        meta = {
            "kind": "words", "label": label, "ckpt": ckpt_id, "k": k, "seed": seed,
            "use_lora": use_lora, "renderer": rend, "cfg": [cfg_text, cfg_style],
            "nfe": nfe, "solver": solver, "max_refs": eff_max_refs, "nib_scale": nib_scale,
            "manifest_full_hash": m_hash, "schema_v": 2,
        }
        if use_lora:
            meta["lora"] = {"targets": list(lora_targets), "rank": lora_rank, "steps": lora_steps, "lr": lora_lr, "anchor": lora_anchor, "prior": lora_prior}
        return _run_fingerprint(meta)

    def _load_valid_cache(cp: Path, fp: str):
        if not cp.exists():
            return None
        d = torch.load(cp, map_location="cpu", weights_only=False)
        if d.get("summary", {}).get("run_fingerprint") != fp:
            print(f"Cache fingerprint mismatch for {cp.name}; recomputing.", flush=True)
            return None
        return d["summary"]

    # Check if all requested tags are already cached with matching fingerprints
    plan = []
    for k in ks:
        for use_lora in ([False, True] if k in run_lora_ks else [False]):
            mstr = "lora" if use_lora else "icl"
            tag_a = f"{label}_{mstr}_amr072__k{k}__s{seed}"
            tag_n = f"{label}_{mstr}_neutral__k{k}__s{seed}"
            plan.append((k, use_lora, mstr, tag_a, tag_n, _expected_fp(k, use_lora, "amr072"), _expected_fp(k, use_lora, "neutral")))

    results = {}
    all_hit = True
    for _, _, _, ta, tn, fpa, fpn in plan:
        sa_c = _load_valid_cache(cdir / f"{ta}.pt", fpa)
        sn_c = _load_valid_cache(cdir / f"{tn}.pt", fpn)
        if sa_c is None or sn_c is None:
            all_hit = False
            break
        results[ta] = sa_c
        results[tn] = sn_c
    if all_hit and plan:
        print(f"[{label} s={seed}] All {len(results)} word caches hit (fingerprint verified)!", flush=True)
        return {"results": results, "ref_pool_stats": {"cached": True}}
    results = {}

    ref_cache, ref_is_fallback, ref_pool_stats = _build_fresh49_ref_pool(manifest, jpegs, strokes, model.stats, model.vocab)
    hwd_m, bfid_m, proc, trocr, dp_enc = _load_common_scorers()
    real_ds, galleries = _setup_real_and_galleries(manifest, jpegs, strokes, hwd_m, dp_enc, nib_scale=nib_scale)

    # Only the designated producer writes galleries.pt (bound to full manifest hash & nib_scale) to avoid concurrent races
    gpath = cdir / "galleries.pt"
    if write_gallery:
        need_write = True
        if gpath.exists():
            gd = torch.load(gpath, map_location="cpu", weights_only=False)
            if gd.get("manifest_full_hash") == m_hash and gd.get("nib_scale") == nib_scale and gd.get("writers") == writers:
                need_write = False
        if need_write:
            tmp = cdir / f"galleries.{seed}.pt.tmp"
            torch.save({"writers": writers, "manifest_full_hash": m_hash, "nib_scale": nib_scale, **galleries}, tmp)
            tmp.replace(gpath)
            vol.commit()

    # Precompute AMR profiles per (writer, k)
    profs = {}
    for w in writers:
        r_all = manifest["writer_map"][str(w)]["refs"]
        for k in sorted(set(ks)):
            r_ims = [Image.open(BytesIO(jpegs[i])).convert("RGB") for i in r_all[:k]]
            p = estimate_amr_profile(r_ims, target_height=64)
            profs[(w, k)] = replace(p, nib_width_px=max(1.0, p.nib_width_px * nib_scale), nib_rel_xheight=p.nib_rel_xheight * nib_scale)

    for k, use_lora, mstr, tag_a, tag_n, fpa, fpn in plan:
        cp_a, cp_n = cdir / f"{tag_a}.pt", cdir / f"{tag_n}.pt"
        sa_c, sn_c = _load_valid_cache(cp_a, fpa), _load_valid_cache(cp_n, fpn)
        if sa_c is not None and sn_c is not None:
            results[tag_a] = sa_c
            results[tag_n] = sn_c
            print(f"Cached {tag_a}: HWD={sa_c['hwd']} CER={sa_c['cer']}", flush=True)
            continue

        t0 = time.perf_counter()
        amr_recs, neu_recs = [], []
        eff_k_prefix, eff_k_style = [], []
        adapt_times = []
        gen_time_s = 0.0
        gen_chars = 0
        total_missing = total_sk_fb = total_budget_empty = total_failed_prompts = total_oov_tgt = 0
        writers_with_fb = []
        writers_budget_empty = []
        lora_skipped = 0

        for w in writers:
            r_all = manifest["writer_map"][str(w)]["refs"]
            r_idxs = r_all[:k]
            pool, n_miss, n_fb, lora_pool = _get_writer_pool(r_idxs, ref_cache, ref_is_fallback)
            total_missing += n_miss
            total_sk_fb += n_fb
            if n_miss or n_fb:
                writers_with_fb.append(int(w))
            t_idxs = manifest["writer_map"][str(w)]["targets"]
            if not pool:
                # STRICT K-budget: NEVER peek beyond r_all[:k]! Emit explicit failed blank generations.
                total_budget_empty += 1
                writers_budget_empty.append(int(w))
                blank = Image.new("RGB", (32, 64), (255, 255, 255))
                for ti_pos, tidx in enumerate(t_idxs):
                    gt = tgt_lookup[tidx]["gt_text"]
                    eff_k_prefix.append(0)
                    eff_k_style.append(0)
                    total_failed_prompts += 1
                    amr_recs.append((w, tidx, gt, blank, True))
                    neu_recs.append((w, tidx, gt, blank, True))
                    if save_samples and seed == 42 and w in showcase_writers and ti_pos < 2:
                        (sdir / tag_a).mkdir(parents=True, exist_ok=True)
                        (sdir / tag_n).mkdir(parents=True, exist_ok=True)
                        blank.save(sdir / tag_a / f"w{w:04d}_t{tidx}.png")
                        blank.save(sdir / tag_n / f"w{w:04d}_t{tidx}.png")
                continue

            if use_lora and len(lora_pool) >= 2:
                torch.manual_seed(seed * 10000 + w * 13 + k)
                t_ad = time.perf_counter()
                ctx = adapt_writer_lora(
                    model,
                    lora_pool,
                    steps=lora_steps,
                    rank=lora_rank,
                    lr=lora_lr,
                    prior_weight=lora_prior,
                    target_modules=tuple(lora_targets),
                    anchor_weight=lora_anchor,
                    amp_bf16=True,
                )
            else:
                if use_lora:
                    lora_skipped += 1
                t_ad = None
                ctx = nullcontext()

            prof = profs[(w, k)]
            with ctx:
                if t_ad is not None:
                    torch.cuda.synchronize()
                    adapt_times.append(time.perf_counter() - t_ad)
                for ti_pos, tidx in enumerate(t_idxs):
                    gt = tgt_lookup[tidx]["gt_text"]
                    total_oov_tgt += sum(1 for c in gt if c not in vocab_set)
                    sel = select_char_rag_refs(
                        pool, gt, max_tokens=max_ref_len, max_refs=eff_max_refs, token_len_fn=lambda s: len(s.pen), allow_overflow=True
                    )
                    chosen = [pool[i] for i in sel] if sel else pool[:eff_max_refs]
                    eff_k_prefix.append(len(chosen))
                    eff_k_style.append(len(pool))
                    torch.manual_seed(seed * 1000000 + tidx)
                    tg0 = time.perf_counter()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        gs = model.sample_many(chosen, [gt], style_refs=pool, **sampling)[0]
                    torch.cuda.synchronize()
                    gen_time_s += time.perf_counter() - tg0
                    gen_chars += len(gt)
                    amr_im, neu_im, blk = _render_pair(gs.geometry, prof, seed=tidx, pad_amr=2, pad_neu=4)
                    amr_recs.append((w, tidx, gt, amr_im, blk))
                    neu_recs.append((w, tidx, gt, neu_im, blk))
                    if save_samples and seed == 42 and w in showcase_writers and ti_pos < 2:
                        (sdir / tag_a).mkdir(parents=True, exist_ok=True)
                        (sdir / tag_n).mkdir(parents=True, exist_ok=True)
                        amr_im.save(sdir / tag_a / f"w{w:04d}_t{tidx}.png")
                        neu_im.save(sdir / tag_n / f"w{w:04d}_t{tidx}.png")

        # Restore target ordering to match manifest["targets"] (same as baselines!)
        order = {t["idx"]: i for i, t in enumerate(manifest["targets"])}
        amr_recs.sort(key=lambda r: order[r[1]])
        neu_recs.sort(key=lambda r: order[r[1]])

        common_extra = {
            "label": label,
            "ckpt_path": ckpt_path,
            "mode": mstr,
            "k": k,
            "seed": seed,
            "cfg": [cfg_text, cfg_style],
            "nfe": nfe,
            "solver": solver,
            "max_refs": eff_max_refs,
            "effective_k_prefix": round(float(np.mean(eff_k_prefix)), 2),
            "effective_k_style": round(float(np.mean(eff_k_style)), 2),
            "adapt_time_s_per_writer": round(float(np.mean(adapt_times)), 2) if adapt_times else 0.0,
            "lora_skipped_writers": lora_skipped,
            "chars_per_sec": round(gen_chars / max(1e-6, gen_time_s), 1),
            "n_ref_skeleton_fb": total_sk_fb,
            "n_ref_missing": total_missing,
            "n_budget_empty_pool_writers": total_budget_empty,
            "writers_budget_empty": writers_budget_empty,
            "n_failed_prompts": total_failed_prompts,
            "n_writers_with_fb": len(writers_with_fb),
            "writers_with_fb": writers_with_fb,
            "n_oov_tgt_chars": total_oov_tgt,
            "manifest_full_hash": m_hash,
            "ckpt_identity": ckpt_id,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if use_lora:
            common_extra["lora"] = {
                "targets": lora_targets,
                "rank": lora_rank,
                "steps": lora_steps,
                "lr": lora_lr,
                "anchor": lora_anchor,
                "prior": lora_prior,
            }

        sa = _score_word_records(
            tag_a, amr_recs, real_ds, galleries, writers, hwd_m, bfid_m, proc, trocr, dp_enc, real_cer, real_cer_s, cp_a,
            extra=dict(common_extra, variant=f"{label}_{mstr}_amr072", renderer="amr072", nib_scale=nib_scale, run_fingerprint=fpa),
        )
        sn = _score_word_records(
            tag_n, neu_recs, real_ds, galleries, writers, hwd_m, bfid_m, proc, trocr, dp_enc, real_cer, real_cer_s, cp_n,
            extra=dict(common_extra, variant=f"{label}_{mstr}_neutral", renderer="neutral", run_fingerprint=fpn),
        )
        results[tag_a] = sa
        results[tag_n] = sn
        print(
            f"{tag_a:40s}: HWD={sa['hwd']} BFID={sa['bfid']} CER={sa['cer']} (s={sa['cer_strip']}) "
            f"hwd_t1={sa['hwd_vgg_raw']['top1']}(w={sa['hwd_vgg_raw']['writer_top1']}) "
            f"dp_raw={sa['dp_raw']['top1']} dp_amr={sa['dp_amr']['top1']} "
            f"effK={sa['effective_k_prefix']}/{sa['effective_k_style']} adapt={sa['adapt_time_s_per_writer']}s "
            f"cps={sa['chars_per_sec']} ({sa['elapsed_s']}s)",
            flush=True,
        )
        print(
            f"{tag_n:40s}: HWD={sn['hwd']} BFID={sn['bfid']} CER={sn['cer']} (s={sn['cer_strip']}) "
            f"hwd_t1={sn['hwd_vgg_raw']['top1']}(w={sn['hwd_vgg_raw']['writer_top1']})",
            flush=True,
        )
        vol.commit()

    return {"results": results, "ref_pool_stats": ref_pool_stats}


@app.function(image=torch_image, gpu="L40S", cpu=4, memory=16384, volumes={"/vol": vol}, timeout=7200)
def run_sf_lines(
    label: str,
    ckpt_path: str,
    *,
    line_ks: list[int] = [5, 15, 50],
    seeds: list[int] = [42],
    multi_seed_k: int = 50,
    cfg_text: float = 1.5,
    cfg_style: float = 2.5,
    nfe: int = 40,
    solver: str = "euler",
    max_refs: int = 0,
    max_chunk_chars: int = 44,
    space_gap: float = 1.05,
    nib_scale: float = 0.72,
    run_lora_ks: list[int] = [],
    lora_targets: list[str] = ["ref_kv", "proj"],
    lora_rank: int = 8,
    lora_steps: int = 100,
    lora_lr: float = 3e-4,
    lora_anchor: float = 0.5,
    lora_prior: float = 0.05,
    save_samples: bool = True,
    write_gallery: bool = False,
) -> dict:
    """Evaluate StrokeFlow-IC on the 355 strictly ref+gallery-disjoint official aimagelab/HWD iam_lines."""
    import editdistance
    import numpy as np
    import torch
    from PIL import Image
    from hwd.datasets import FolderDataset

    from handwriting.eval.amr import estimate_amr_profile
    from handwriting.model.lora_tta import adapt_writer_lora
    from handwriting.model.retrieval import select_char_rag_refs
    import synthesize_from_sample as synth
    from modal_stage3_3_bench import (
        _hwd_features,
        _load_common_scorers,
        _load_fresh49_and_strokes,
        _trocr_preds,
    )

    vol.reload()
    fdir, manifest, jpegs, strokes = _load_fresh49_and_strokes()
    cdir = fdir / "eval_cache"
    sdir = fdir / "samples" / f"{label}_lines"
    ldir = VOL / "data" / "iam" / "hwd_iam_lines"
    selected_lines = json.loads((fdir / "fresh49_iam_lines_manifest.json").read_text())
    ceil_meta = json.loads((fdir / "ceilings_and_lines.json").read_text())
    ref_l_cer = float(ceil_meta["iam_lines_sota"]["reference"]["cer"])
    writers = sorted({int(x["writer_id"]) for x in selected_lines})
    lines_by_w = defaultdict(list)
    for it in selected_lines:
        lines_by_w[int(it["writer_id"])].append(it)
    # Showcase: 8 distinct writers' first line (preferring 22..52 chars for clean visual grid)
    showcase_stems = set()
    for w in writers:
        cands = [it for it in lines_by_w[w] if 22 <= len(it["gt_text"]) <= 52] or lines_by_w[w]
        showcase_stems.add(cands[0]["stem"])
        if len(showcase_stems) >= 8:
            break

    # Extract official 355 reference lines to /tmp SSD
    ref_l_dir = Path("/tmp/f49_sf_lines_ref")
    if ref_l_dir.exists():
        shutil.rmtree(ref_l_dir)
    ref_l_dir.mkdir(parents=True)
    ref_imgs = []
    with zipfile.ZipFile(ldir / "iam_lines__reference.zip") as zf:
        for it in selected_lines:
            p = ref_l_dir / it["rel"]
            p.parent.mkdir(parents=True, exist_ok=True)
            raw = zf.read("reference/" + it["rel"])
            p.write_bytes(raw)
            ref_imgs.append(Image.open(BytesIO(raw)).convert("RGB"))
    ref_l_ds = FolderDataset(str(ref_l_dir))

    model, _ = synth.load_generator(Path(ckpt_path), "cuda")
    max_ref_len = getattr(model, "max_ref_len", 1024)
    eff_max_refs = max_refs if max_refs > 0 else (15 if max_ref_len >= 1024 else 10)
    sampling = dict(solver=solver, nfe=nfe, cfg_text=cfg_text, cfg_style=cfg_style, style_cfg_interval=None, decode_guardrails=False)
    vocab_set = set(model.vocab.ids.keys())

    ref_cache, ref_is_fallback, ref_pool_stats = _build_fresh49_ref_pool(manifest, jpegs, strokes, model.stats, model.vocab)
    hwd_m, bfid_m, proc, trocr, _ = _load_common_scorers()

    # Reference line VGG-16 features + exact patch sums/counts (for exact patch-weighted HWD bootstrap)
    m_hash = _manifest_full_hash(manifest, selected_lines)
    ckpt_id = _ckpt_identity(ckpt_path)
    ref_hwd_path = cdir / "lines_hwd_patch__reference.pt"
    if ref_hwd_path.exists():
        rd = torch.load(ref_hwd_path, map_location="cpu", weights_only=False)
        ref_hwd_f, ref_psum, ref_pcnt = rd["hwd_f"].float(), rd["psum"].float(), rd["pcnt"].long()
    else:
        ref_hwd_f, ref_psum, ref_pcnt = _hwd_patch_stats(ref_imgs, hwd_m)
        tmp = ref_hwd_path.with_suffix(".pt.tmp")
        torch.save({"hwd_f": ref_hwd_f.half(), "psum": ref_psum.half(), "pcnt": ref_pcnt, "wids": [int(it["writer_id"]) for it in selected_lines], "manifest_full_hash": m_hash}, tmp)
        tmp.replace(ref_hwd_path)
    ref_wids = [int(it["writer_id"]) for it in selected_lines]

    profs = {}
    for w in writers:
        r_all = manifest["writer_map"][str(w)]["refs"]
        for k in sorted(set(line_ks)):
            r_ims = [Image.open(BytesIO(jpegs[i])).convert("RGB") for i in r_all[:k]]
            p = estimate_amr_profile(r_ims, target_height=64)
            profs[(w, k)] = replace(p, nib_width_px=max(1.0, p.nib_width_px * nib_scale), nib_rel_xheight=p.nib_rel_xheight * nib_scale)

    def _line_fp(k: int, seed: int, use_lora: bool, lmode: str, rend: str) -> str:
        meta = {
            "kind": "lines", "label": label, "ckpt": ckpt_id, "k": k, "seed": seed,
            "use_lora": use_lora, "line_mode": lmode, "renderer": rend,
            "cfg": [cfg_text, cfg_style], "nfe": nfe, "solver": solver, "max_refs": eff_max_refs,
            "max_chunk_chars": max_chunk_chars, "space_gap": space_gap, "nib_scale": nib_scale,
            "manifest_full_hash": m_hash, "schema_v": 2,
        }
        if use_lora:
            meta["lora"] = {"targets": list(lora_targets), "rank": lora_rank, "steps": lora_steps, "lr": lora_lr, "anchor": lora_anchor, "prior": lora_prior}
        return _run_fingerprint(meta)

    results = {}
    for k in line_ks:
        k_seeds = seeds if k == multi_seed_k else [seeds[0]]
        for seed in k_seeds:
            for use_lora in ([False, True] if k in run_lora_ks else [False]):
                mstr = "lora" if use_lora else "icl"
                tags = {
                    ("direct", "amr072"): f"lines__{label}_{mstr}_direct_amr072__k{k}__s{seed}",
                    ("direct", "neutral"): f"lines__{label}_{mstr}_direct_neutral__k{k}__s{seed}",
                    ("wordcomp", "amr072"): f"lines__{label}_{mstr}_wordcomp_amr072__k{k}__s{seed}",
                    ("wordcomp", "neutral"): f"lines__{label}_{mstr}_wordcomp_neutral__k{k}__s{seed}",
                }
                fps = {key: _line_fp(k, seed, use_lora, key[0], key[1]) for key in tags}
                cached_ok = {}
                for key, tg in tags.items():
                    cp = cdir / f"{tg}.pt"
                    if cp.exists():
                        d = torch.load(cp, map_location="cpu", weights_only=False)
                        if d.get("summary", {}).get("run_fingerprint") == fps[key]:
                            cached_ok[tg] = d["summary"]
                if len(cached_ok) == len(tags):
                    for tg, sm in cached_ok.items():
                        results[tg] = sm
                        print(f"Cached {tg}: HWD={sm['hwd']} CER={sm['cer']}", flush=True)
                    continue

                t0 = time.perf_counter()
                imgs_map = {key: {} for key in tags}
                blanks_map = {key: {} for key in tags}
                n_lines_split = 0
                n_chunks_total = 0
                n_words_total = 0
                n_empty_seg_direct = 0
                n_empty_seg_wc = 0
                n_oov_chars = 0
                n_budget_empty = 0
                lora_skipped = 0
                eff_k_prefix_d, eff_k_prefix_wc, eff_k_style = [], [], []
                adapt_times = []
                gen_s_direct = gen_s_wordcomp = 0.0
                total_chars = 0

                for w in writers:
                    r_all = manifest["writer_map"][str(w)]["refs"]
                    pool, _, _, lora_pool = _get_writer_pool(r_all[:k], ref_cache, ref_is_fallback)
                    if not pool:
                        # STRICT K-budget: NEVER peek beyond r_all[:k]!
                        n_budget_empty += 1
                        blank = Image.new("RGB", (32, 64), (255, 255, 255))
                        for it in lines_by_w[w]:
                            for key in tags:
                                imgs_map[key][it["stem"]] = blank
                                blanks_map[key][it["stem"]] = True
                            eff_k_style.append(0)
                        continue
                    if use_lora and len(lora_pool) >= 2:
                        torch.manual_seed(seed * 10000 + w * 13 + k)
                        t_ad = time.perf_counter()
                        ctx = adapt_writer_lora(
                            model,
                            lora_pool,
                            steps=lora_steps,
                            rank=lora_rank,
                            lr=lora_lr,
                            prior_weight=lora_prior,
                            target_modules=tuple(lora_targets),
                            anchor_weight=lora_anchor,
                            amp_bf16=True,
                        )
                    else:
                        if use_lora:
                            lora_skipped += 1
                        t_ad = None
                        ctx = nullcontext()

                    prof = profs[(w, k)]
                    with ctx:
                        if t_ad is not None:
                            torch.cuda.synchronize()
                            adapt_times.append(time.perf_counter() - t_ad)
                        for li, it in enumerate(lines_by_w[w]):
                            gt = it["gt_text"].strip()
                            stem = it["stem"]
                            n_oov_chars += sum(1 for c in gt if c not in vocab_set)
                            total_chars += len(gt)
                            eff_k_style.append(len(pool))
                            base_seed = seed * 1000000 + w * 1000 + li * 37

                            # (A) Direct full-line (clean midpoint space split if len > max_chunk_chars)
                            chunks = _split_line_text(gt, max_chars=max_chunk_chars)
                            if len(chunks) > 1:
                                n_lines_split += 1
                            n_chunks_total += len(chunks)
                            c_geoms = []
                            td0 = time.perf_counter()
                            for ci, ch_txt in enumerate(chunks):
                                if not ch_txt:
                                    continue
                                sel = select_char_rag_refs(
                                    pool, ch_txt, max_tokens=max_ref_len, max_refs=eff_max_refs, token_len_fn=lambda s: len(s.pen), allow_overflow=True
                                )
                                chosen = [pool[i] for i in sel] if sel else pool[:eff_max_refs]
                                eff_k_prefix_d.append(len(chosen))
                                torch.manual_seed(base_seed + ci)
                                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                                    gs = model.sample_many(chosen, [ch_txt], style_refs=pool, **sampling)[0]
                                c_geoms.append(gs.geometry)
                            torch.cuda.synchronize()
                            gen_s_direct += time.perf_counter() - td0
                            d_geom, ne_d = _concat_geometries_horizontal(c_geoms, space_gap=space_gap)
                            n_empty_seg_direct += ne_d
                            d_amr, d_neu, d_blk = _render_pair(d_geom, prof, seed=base_seed, pad_amr=4, pad_neu=4)
                            imgs_map[("direct", "amr072")][stem] = d_amr
                            imgs_map[("direct", "neutral")][stem] = d_neu
                            blanks_map[("direct", "amr072")][stem] = d_blk
                            blanks_map[("direct", "neutral")][stem] = d_blk

                            # (B) Word-composition (matching DiffusionPen official iam_lines protocol)
                            w_tokens = gt.split()
                            n_words_total += len(w_tokens)
                            w_geoms = []
                            tw0 = time.perf_counter()
                            for wi, wt in enumerate(w_tokens):
                                sel = select_char_rag_refs(
                                    pool, wt, max_tokens=max_ref_len, max_refs=eff_max_refs, token_len_fn=lambda s: len(s.pen), allow_overflow=True
                                )
                                chosen = [pool[i] for i in sel] if sel else pool[:eff_max_refs]
                                eff_k_prefix_wc.append(len(chosen))
                                torch.manual_seed(base_seed + 500 + wi)
                                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                                    gs = model.sample_many(chosen, [wt], style_refs=pool, **sampling)[0]
                                w_geoms.append(gs.geometry)
                            torch.cuda.synchronize()
                            gen_s_wordcomp += time.perf_counter() - tw0
                            wc_geom, ne_wc = _concat_geometries_horizontal(w_geoms, space_gap=space_gap)
                            n_empty_seg_wc += ne_wc
                            wc_amr, wc_neu, wc_blk = _render_pair(wc_geom, prof, seed=base_seed + 1, pad_amr=4, pad_neu=4)
                            imgs_map[("wordcomp", "amr072")][stem] = wc_amr
                            imgs_map[("wordcomp", "neutral")][stem] = wc_neu
                            blanks_map[("wordcomp", "amr072")][stem] = wc_blk
                            blanks_map[("wordcomp", "neutral")][stem] = wc_blk

                # Score all 4 variants on the exact 355 lines
                for (lmode, rend), tg in tags.items():
                    mdir = Path(f"/tmp/s33_gen_{tg}")
                    if mdir.exists():
                        shutil.rmtree(mdir)
                    mdir.mkdir(parents=True)
                    ordered_imgs = []
                    ordered_gts = []
                    ordered_blanks = []
                    for it in selected_lines:
                        im = imgs_map[(lmode, rend)][it["stem"]]
                        p = mdir / it["rel"]
                        p.parent.mkdir(parents=True, exist_ok=True)
                        im.save(p)
                        ordered_imgs.append(im)
                        ordered_gts.append(it["gt_text"].strip())
                        ordered_blanks.append(bool(blanks_map[(lmode, rend)][it["stem"]]))
                        if save_samples and seed == 42 and it["stem"] in showcase_stems:
                            (sdir / tg).mkdir(parents=True, exist_ok=True)
                            im.save(sdir / tg / f"{it['stem']}.png")

                    lhwd = float(hwd_m(FolderDataset(str(mdir)), ref_l_ds))
                    lbfid = float(bfid_m(FolderDataset(str(mdir)), ref_l_ds))
                    preds = _trocr_preds(ordered_imgs, proc, trocr, bs=32, max_tok=96)
                    ed = sum(editdistance.eval(pr, g) for pr, g in zip(preds, ordered_gts))
                    ch = sum(max(1, len(g)) for g in ordered_gts)
                    lcer = ed / max(1, ch)
                    eds = sum(editdistance.eval(pr.strip(" .,;:'\""), g.strip(" .,;:'\"")) for pr, g in zip(preds, ordered_gts))
                    chs = sum(max(1, len(g.strip(" .,;:'\""))) for g in ordered_gts)
                    lcer_s = eds / max(1, chs)
                    hwd_f, g_psum, g_pcnt = _hwd_patch_stats(ordered_imgs, hwd_m)
                    writer_hwd_img = {}
                    writer_hwd_patch = {}
                    for w in writers:
                        gi = [i for i, it in enumerate(selected_lines) if int(it["writer_id"]) == w]
                        ri = [i for i, rw in enumerate(ref_wids) if rw == w]
                        if gi and ri:
                            writer_hwd_img[str(w)] = float(torch.linalg.vector_norm(hwd_f[gi].mean(0) - ref_hwd_f[ri].mean(0)).item())
                            gm = g_psum[gi].sum(0) / g_pcnt[gi].sum().clamp_min(1).float()
                            rm = ref_psum[ri].sum(0) / ref_pcnt[ri].sum().clamp_min(1).float()
                            writer_hwd_patch[str(w)] = float(torch.linalg.vector_norm(gm - rm).item())

                    rec = {
                        "tag": tg,
                        "label": label,
                        "mode": mstr,
                        "line_mode": lmode,
                        "renderer": rend,
                        "k": k,
                        "seed": seed,
                        "cfg": [cfg_text, cfg_style],
                        "n": len(ordered_imgs),
                        "n_blank": int(sum(ordered_blanks)),
                        "n_empty_segments": n_empty_seg_direct if lmode == "direct" else n_empty_seg_wc,
                        "n_budget_empty_pool_writers": n_budget_empty,
                        "lora_skipped_writers": lora_skipped,
                        "effective_k_prefix": round(float(np.mean(eff_k_prefix_d if lmode == "direct" else eff_k_prefix_wc)), 2) if (eff_k_prefix_d if lmode == "direct" else eff_k_prefix_wc) else 0.0,
                        "effective_k_style": round(float(np.mean(eff_k_style)), 2) if eff_k_style else 0.0,
                        "hwd": round(lhwd, 4),
                        "bfid": round(lbfid, 4),
                        "cer": round(lcer, 4),
                        "delta_cer": round(lcer - ref_l_cer, 4),
                        "cer_strip": round(lcer_s, 4),
                        "writer_hwd_patch_mean": round(float(np.mean(list(writer_hwd_patch.values()))), 4),
                        "writer_hwd_img_proxy_mean": round(float(np.mean(list(writer_hwd_img.values()))), 4),
                        "n_lines_split": n_lines_split if lmode == "direct" else 0,
                        "n_chunks_total": n_chunks_total if lmode == "direct" else n_words_total,
                        "max_chunk_chars": max_chunk_chars,
                        "space_gap": space_gap,
                        "n_oov_chars": n_oov_chars,
                        "adapt_time_s_per_writer": round(float(np.mean(adapt_times)), 2) if adapt_times else 0.0,
                        "chars_per_sec": round(total_chars / max(1e-6, gen_s_direct if lmode == "direct" else gen_s_wordcomp), 1),
                        "run_fingerprint": fps[(lmode, rend)],
                        "manifest_full_hash": m_hash,
                        "ckpt_identity": ckpt_id,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                    per_line = [
                        {
                            "w": int(it["writer_id"]),
                            "stem": it["stem"],
                            "gt": g,
                            "pred": pr,
                            "ed": editdistance.eval(pr, g),
                            "ch": max(1, len(g)),
                            "blank": blk,
                        }
                        for it, g, pr, blk in zip(selected_lines, ordered_gts, preds, ordered_blanks)
                    ]
                    cp = cdir / f"{tg}.pt"
                    tmp = cp.with_suffix(".pt.tmp")
                    torch.save({"summary": rec, "per_line": per_line, "writer_hwd": writer_hwd_img, "writer_hwd_patch": writer_hwd_patch, "hwd_f": hwd_f.half()}, tmp)
                    tmp.replace(cp)
                    results[tg] = rec
                    print(
                        f"{tg:54s}: HWD={rec['hwd']} (patch={rec['writer_hwd_patch_mean']}) BFID={rec['bfid']} CER={rec['cer']} (Δ={rec['delta_cer']:+.4f}) "
                        f"blk={rec['n_blank']} split={rec['n_lines_split']} cps={rec['chars_per_sec']}",
                        flush=True,
                    )
                vol.commit()

    return {"results": results, "ref_pool_stats": ref_pool_stats, "showcase_stems": sorted(showcase_stems)}


@app.function(image=torch_image, gpu="L40S", cpu=4, memory=16384, volumes={"/vol": vol}, timeout=3600)
def analyze_and_plot(
    sf_labels: list[str],
    champ_label: str,
    n_boot: int = 1000,
    seeds: list[int] = SEEDS,
    ks: list[int] = KS,
    make_grids: bool = True,
) -> tuple[dict, dict[str, bytes]]:
    """Compute exact 1,000x paired writer-level bootstrap 95% CIs (words + iam_lines), matched-subset sensitivity,
    and render crisp 300-dpi publication figures."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from modal_stage3_3_bench import (
        _dp_features,
        _hwd_features,
        _load_common_scorers,
        _load_fresh49_and_strokes,
        _setup_real_and_galleries,
        _tight_crop_horiz,
    )

    vol.reload()
    fdir, manifest, jpegs, strokes = _load_fresh49_and_strokes()
    cdir = fdir / "eval_cache"
    ldir = VOL / "data" / "iam" / "hwd_iam_lines"
    writers = manifest["writers"]
    n_w = len(writers)
    w_to_pos = {w: i for i, w in enumerate(writers)}
    ceil_meta = json.loads((fdir / "ceilings_and_lines.json").read_text())

    # Load or compute galleries (validate full manifest hash, writer order, and nib_scale)
    m_hash = _manifest_full_hash(manifest)
    expected_tgt_order = [(int(t["writer_id"]), int(t["idx"]), str(t["gt_text"]).strip()) for t in manifest["targets"]]
    gpath = cdir / "galleries.pt"
    galleries = None
    hwd_m = dp_enc = None
    if gpath.exists():
        gdata = torch.load(gpath, map_location="cpu", weights_only=False)
        if gdata.get("writers") == writers and gdata.get("manifest_full_hash") == m_hash and gdata.get("nib_scale") == 0.72:
            galleries = {k: v for k, v in gdata.items() if k not in ("writers", "manifest_full_hash", "nib_scale")}
    if galleries is None:
        hwd_m, _, _, _, dp_enc = _load_common_scorers()
        _, galleries = _setup_real_and_galleries(manifest, jpegs, strokes, hwd_m, dp_enc, nib_scale=0.72)
        tmp = cdir / "galleries.analyze.pt.tmp"
        torch.save({"writers": writers, "manifest_full_hash": m_hash, "nib_scale": 0.72, **galleries}, tmp)
        tmp.replace(gpath)

    # Identify the 473 non-blank target indices from real_ink_amr072 (for matched-subset sensitivity)
    ceil_amr = torch.load(cdir / "real_ink_amr072.pt", map_location="cpu", weights_only=False)
    valid_tgt_idxs = {r["idx"] for r in ceil_amr["per_sample"] if not r.get("blank", False)}
    print(f"Matched subset (non-blank real_ink_amr072): {len(valid_tgt_idxs)}/{len(ceil_amr['per_sample'])}", flush=True)

    # Discover all available word variants
    variants = ["dp_native5", "dp_fixed5", "dp_raw_mean", "dp_norm_rescaled", "emuru"]
    for lbl in sf_labels:
        for mstr in ("icl", "lora"):
            for rend in ("amr072", "neutral"):
                variants.append(f"{lbl}_{mstr}_{rend}")

    # Pre-normalize fixed 49-way gallery centroids
    cents = {k: F.normalize(galleries[k].float(), dim=-1) for k in ("dp_raw", "dp_amr", "hwd_raw", "hwd_amr")}

    def _validate_word_cache(d: dict, name: str):
        ps = d["per_sample"]
        obs_order = [(int(r["w"]), int(r["idx"]), str(r["gt"]).strip()) for r in ps]
        assert obs_order == expected_tgt_order, f"Ordered sample mismatch in {name} (len={len(obs_order)} vs {len(expected_tgt_order)})"
        assert len(d["dp_f"]) == len(ps) and len(d["hwd_f"]) == len(ps), f"Feature length mismatch in {name}"
        assert set(d["writer_hwd"].keys()) == {str(w) for w in writers}, f"Writer HWD keys mismatch in {name}"

    def extract_writer_arrays(variant: str, k: int, subset_idxs: set[int] | None = None):
        """Return per-writer arrays across all available seeds for exact paired writer-level bootstrap.
        Note: writer_hwd_img_proxy is the equal-image-weight Euclidean distance between writer-mean VGG-16
        embeddings (a separate proxy from patch-weighted official HWDScore; see official.hwd_mean)."""
        loaded = []
        loaded_seeds = []
        for s in seeds:
            p = cdir / f"{variant}__k{k}__s{s}.pt"
            if p.exists():
                d = torch.load(p, map_location="cpu", weights_only=False)
                _validate_word_cache(d, p.name)
                loaded.append(d)
                loaded_seeds.append(int(s))
        if not loaded:
            return None
        # Also include official summary stats (mean across seeds)
        sums = [d["summary"] for d in loaded]
        ed = np.zeros(n_w); ch = np.zeros(n_w)
        eds = np.zeros(n_w); chs = np.zeros(n_w)
        whwd = np.zeros(n_w)
        hits = {g: np.zeros(n_w) for g in cents}
        cnts = np.zeros(n_w)
        whits = {g: np.zeros(n_w) for g in cents}
        for d in loaded:
            for g, cn in cents.items():
                fkey = "dp_f" if g.startswith("dp_") else "hwd_f"
                fn = F.normalize(d[fkey].float(), dim=-1)
                sims = fn @ cn.T
                preds_w = sims.argmax(dim=-1).numpy()
                by_w = defaultdict(list)
                for i, ps in enumerate(d["per_sample"]):
                    if subset_idxs is not None and ps["idx"] not in subset_idxs:
                        continue
                    wi = w_to_pos[ps["w"]]
                    hits[g][wi] += float(preds_w[i] == wi)
                    by_w[wi].append(i)
                for wi, idxs in by_w.items():
                    agg = F.normalize(fn[idxs].mean(0), dim=-1)
                    whits[g][wi] += float(int((agg @ cn.T).argmax()) == wi)
            for ps in d["per_sample"]:
                if subset_idxs is not None and ps["idx"] not in subset_idxs:
                    continue
                wi = w_to_pos[ps["w"]]
                ed[wi] += ps["ed"]; ch[wi] += ps["ch"]
                eds[wi] += ps["ed_s"]; chs[wi] += ps["ch_s"]
                cnts[wi] += 1
            for wi, w in enumerate(writers):
                whwd[wi] += float(d["writer_hwd"][str(w)])
        ns = len(loaded)
        whwd /= ns
        for g in cents:
            whits[g] /= ns
        return {
            "n_seeds": ns,
            "loaded_seeds": loaded_seeds,
            "ed": ed, "ch": ch, "eds": eds, "chs": chs, "cnts": cnts,
            "writer_hwd_img_proxy": whwd,
            "hits": hits,
            "whits": whits,
            "official": {
                "hwd_official_mean": round(float(np.mean([x["hwd"] for x in sums])), 4),
                "hwd_official_std": round(float(np.std([x["hwd"] for x in sums])), 4),
                "hwd_mean": round(float(np.mean([x["hwd"] for x in sums])), 4),
                "hwd_std": round(float(np.std([x["hwd"] for x in sums])), 4),
                "bfid_mean": round(float(np.mean([x["bfid"] for x in sums])), 2),
                "cer_mean": round(float(np.mean([x["cer"] for x in sums])), 4),
                "cer_strip_mean": round(float(np.mean([x["cer_strip"] for x in sums])), 4),
                "n_blank_mean": round(float(np.mean([x["n_blank"] for x in sums])), 2),
                "effective_k": sums[0].get("effective_k", sums[0].get("effective_k_prefix")),
                "effective_k_style": sums[0].get("effective_k_style"),
                "mean_emb_norm": round(float(np.mean([x["mean_emb_norm"] for x in sums])), 2) if "mean_emb_norm" in sums[0] else None,
                "adapt_time_s_per_writer": round(float(np.mean([x["adapt_time_s_per_writer"] for x in sums])), 2) if "adapt_time_s_per_writer" in sums[0] else 0.0,
                "chars_per_sec": round(float(np.mean([x["chars_per_sec"] for x in sums])), 1) if "chars_per_sec" in sums[0] else None,
                "n_ref_skeleton_fb": sums[0].get("n_ref_skeleton_fb", 0),
                "n_budget_empty_pool_writers": sums[0].get("n_budget_empty_pool_writers", 0),
                "n_failed_prompts": sums[0].get("n_failed_prompts", 0),
            },
        }

    # Same bootstrap index matrix across ALL variants (exact paired writer-level bootstrap!)
    rng = np.random.default_rng(2026)
    boot_idx = rng.integers(0, n_w, size=(n_boot, n_w))

    def eval_obs_and_boot(arr, include_hwd_proxy: bool = True):
        obs = {
            "cer": float(arr["ed"].sum() / max(1.0, arr["ch"].sum())),
            "cer_strip": float(arr["eds"].sum() / max(1.0, arr["chs"].sum())),
        }
        ed_b = arr["ed"][boot_idx].sum(1)
        ch_b = np.maximum(1.0, arr["ch"][boot_idx].sum(1))
        eds_b = arr["eds"][boot_idx].sum(1)
        chs_b = np.maximum(1.0, arr["chs"][boot_idx].sum(1))
        cnt_b = np.maximum(1.0, arr["cnts"][boot_idx].sum(1))
        bm = {
            "cer": ed_b / ch_b,
            "cer_strip": eds_b / chs_b,
        }
        if include_hwd_proxy:
            obs["writer_hwd_img_proxy"] = float(arr["writer_hwd_img_proxy"].mean())
            bm["writer_hwd_img_proxy"] = arr["writer_hwd_img_proxy"][boot_idx].mean(1)
        tot_cnt = max(1.0, arr["cnts"].sum())
        for g in cents:
            obs[f"{g}_t1"] = float(arr["hits"][g].sum() / tot_cnt)
            obs[f"{g}_wt1"] = float(arr["whits"][g].mean())
            bm[f"{g}_t1"] = arr["hits"][g][boot_idx].sum(1) / cnt_b
            bm[f"{g}_wt1"] = arr["whits"][g][boot_idx].mean(1)
        return obs, bm

    def ci_dict(obs_val, vec):
        return {
            "point": round(float(obs_val), 4),
            "mean": round(float(obs_val), 4),
            "lo": round(float(np.percentile(vec, 2.5)), 4),
            "hi": round(float(np.percentile(vec, 97.5)), 4),
        }

    cache_arr = {}
    cache_obs = {}
    cache_boot = {}
    word_table = {}
    for v in variants:
        for k in ks:
            arr = extract_writer_arrays(v, k)
            if arr is None:
                continue
            cache_arr[(v, k)] = arr
            obs, bm = eval_obs_and_boot(arr, include_hwd_proxy=True)
            cache_obs[(v, k)] = obs
            cache_boot[(v, k)] = bm
            word_table.setdefault(v, {})[str(k)] = {
                "n_seeds": arr["n_seeds"],
                "loaded_seeds": arr["loaded_seeds"],
                **arr["official"],
                "ci": {mk: ci_dict(obs[mk], bm[mk]) for mk in bm},
            }

    # Matched-subset sensitivity (473 non-blank real_ink_amr072 targets) at K=5 and K=50 (+ ceilings)
    matched_subset = {}
    for ctag in ("real_raw", "real_ink_amr072", "real_ink_neutral"):
        cd = torch.load(cdir / f"{ctag}.pt", map_location="cpu", weights_only=False)
        keep = [i for i, ps in enumerate(cd["per_sample"]) if ps["idx"] in valid_tgt_idxs]
        ed_m = sum(cd["per_sample"][i]["ed"] for i in keep)
        ch_m = sum(cd["per_sample"][i]["ch"] for i in keep)
        eds_m = sum(cd["per_sample"][i]["ed_s"] for i in keep)
        chs_m = sum(cd["per_sample"][i]["ch_s"] for i in keep)
        hf = F.normalize(cd["hwd_f"][keep].float(), dim=-1)
        df = F.normalize(cd["dp_f"][keep].float(), dim=-1)
        hp = (hf @ cents["hwd_raw"].T).argmax(-1).numpy()
        dp = (df @ cents["dp_raw"].T).argmax(-1).numpy()
        wpos = [w_to_pos[cd["per_sample"][i]["w"]] for i in keep]
        matched_subset[ctag] = {
            "n_targets": len(keep),
            "cer": round(ed_m / max(1, ch_m), 4),
            "cer_strip": round(eds_m / max(1, chs_m), 4),
            "hwd_raw_t1": round(float(np.mean([int(hp[j]) == wpos[j] for j in range(len(keep))])), 4),
            "dp_raw_t1": round(float(np.mean([int(dp[j]) == wpos[j] for j in range(len(keep))])), 4),
        }
    for v in variants:
        for k in (5, 50):
            if (v, k) not in cache_arr:
                continue
            arr = extract_writer_arrays(v, k, subset_idxs=valid_tgt_idxs)
            obs, bm = eval_obs_and_boot(arr, include_hwd_proxy=False)
            matched_subset.setdefault(v, {})[str(k)] = {
                "n_targets": int(arr["cnts"].sum() / arr["n_seeds"]),
                "loaded_seeds": arr["loaded_seeds"],
                "cer": round(obs["cer"], 4),
                "cer_strip": round(obs["cer_strip"], 4),
                "hwd_raw_t1": round(obs["hwd_raw_t1"], 4),
                "dp_raw_t1": round(obs["dp_raw_t1"], 4),
                "ci": {mk: ci_dict(obs[mk], bm[mk]) for mk in ("cer", "cer_strip", "hwd_raw_t1", "dp_raw_t1")},
            }

    # Paired bootstrap deltas: champion variants vs key baselines at every K (require identical seed sets!)
    paired_deltas = {}
    champ_vars = [v for v in (f"{champ_label}_icl_amr072", f"{champ_label}_lora_amr072", f"{champ_label}_icl_neutral") if any((v, k) in cache_boot for k in ks)]
    base_vars = ["dp_native5", "dp_fixed5", "dp_raw_mean", "dp_norm_rescaled", "emuru"]
    for cv in champ_vars:
        for bv in base_vars:
            for k in ks:
                if (cv, k) not in cache_boot or (bv, k) not in cache_boot:
                    continue
                assert cache_arr[(cv, k)]["loaded_seeds"] == cache_arr[(bv, k)]["loaded_seeds"], (
                    f"Seed-set mismatch pairing {cv} vs {bv} at K={k}: "
                    f"{cache_arr[(cv, k)]['loaded_seeds']} vs {cache_arr[(bv, k)]['loaded_seeds']}"
                )
                d_entry = {"paired_seeds": cache_arr[(cv, k)]["loaded_seeds"]}
                for mk in ("writer_hwd_img_proxy", "cer", "cer_strip", "hwd_raw_t1", "hwd_raw_wt1", "dp_raw_t1", "dp_amr_t1"):
                    obs_d = cache_obs[(cv, k)][mk] - cache_obs[(bv, k)][mk]
                    diff = cache_boot[(cv, k)][mk] - cache_boot[(bv, k)][mk]
                    d_entry[mk] = {
                        "delta": round(float(obs_d), 4),
                        "lo": round(float(np.percentile(diff, 2.5)), 4),
                        "hi": round(float(np.percentile(diff, 97.5)), 4),
                        "boot_frac_lt_0": round(float((diff < 0).mean()), 4),
                    }
                paired_deltas[f"{cv}__vs__{bv}__k{k}"] = d_entry

    # Official aimagelab/HWD iam_lines paired bootstrap (exact patch-weighted writer HWD matching official HWDScore!)
    selected_lines = json.loads((fdir / "fresh49_iam_lines_manifest.json").read_text())
    expected_line_order = [(int(it["writer_id"]), str(it["stem"]), str(it["gt_text"]).strip()) for it in selected_lines]
    ml_hash = _manifest_full_hash(manifest, selected_lines)
    ref_l_wids = [int(it["writer_id"]) for it in selected_lines]
    if hwd_m is None:
        from hwd.scores import HWDScore
        hwd_m = HWDScore(height=32)
        hwd_m.backbone.model.to("cuda").eval()

    def ensure_sota_line_patch_stats(m: str):
        hp = cdir / f"lines_hwd_patch__{m}.pt"
        if hp.exists():
            d = torch.load(hp, map_location="cpu", weights_only=False)
            if d.get("manifest_full_hash") == ml_hash and "psum" in d and "pcnt" in d:
                return d["hwd_f"].float(), d["psum"].float(), d["pcnt"].long()
        imgs = []
        with zipfile.ZipFile(ldir / f"iam_lines__{m}.zip") as zf:
            nset = set(zf.namelist())
            for it in selected_lines:
                zkey = f"{m}/{it['rel']}"
                if zkey not in nset:
                    cand = sorted(n for n in nset if Path(n).stem == it["stem"] and n.endswith(".png"))
                    assert len(cand) == 1, f"Expected 1 PNG for {m}/{it['stem']}, found {cand}"
                    zkey = cand[0]
                imgs.append(Image.open(BytesIO(zf.read(zkey))).convert("RGB"))
        hf, psum, pcnt = _hwd_patch_stats(imgs, hwd_m)
        tmp = hp.with_suffix(".pt.tmp")
        torch.save({"hwd_f": hf.half(), "psum": psum.half(), "pcnt": pcnt, "wids": ref_l_wids, "manifest_full_hash": ml_hash}, tmp)
        tmp.replace(hp)
        return hf, psum, pcnt

    ref_l_hf, ref_l_psum, ref_l_pcnt = ensure_sota_line_patch_stats("reference")
    lines_table = {}
    lines_obs = {}
    lines_boot = {}
    # Published SOTA lines (uncontrolled published-protocol reference budgets)
    for m in ("reference", "emuru", "diffusionpen", "vatrpp", "onedm"):
        d = torch.load(cdir / f"lines__{m}.pt", map_location="cpu", weights_only=False)
        obs_lo = [(int(pl["w"]), str(pl["stem"]), str(pl["gt"]).strip()) for pl in d["per_line"]]
        assert obs_lo == expected_line_order, f"Line order mismatch in lines__{m}.pt"
        hf, psum, pcnt = ensure_sota_line_patch_stats(m)
        ed = np.zeros(n_w); ch = np.zeros(n_w); whwd_p = np.zeros(n_w)
        for pl in d["per_line"]:
            wi = w_to_pos[int(pl["w"])]
            ed[wi] += pl["ed"]; ch[wi] += pl["ch"]
        for wi, w in enumerate(writers):
            gi = [i for i, rw in enumerate(ref_l_wids) if rw == w]
            if gi:
                gm = psum[gi].sum(0) / pcnt[gi].sum().clamp_min(1).float()
                rm = ref_l_psum[gi].sum(0) / ref_l_pcnt[gi].sum().clamp_min(1).float()
                whwd_p[wi] = float(torch.linalg.vector_norm(gm - rm).item())
        obs_m = {"cer": float(ed.sum() / max(1.0, ch.sum())), "writer_hwd_patch": float(whwd_p.mean())}
        bm = {"cer": ed[boot_idx].sum(1) / np.maximum(1.0, ch[boot_idx].sum(1)), "writer_hwd_patch": whwd_p[boot_idx].mean(1)}
        lines_obs[m] = obs_m
        lines_boot[m] = bm
        lines_table[m] = {**d["summary"], "protocol": "published_zip_uncontrolled_ref_budget", "writer_hwd_patch_mean": round(obs_m["writer_hwd_patch"], 4), "ci": {k: ci_dict(obs_m[k], bm[k]) for k in bm}}

    # All StrokeFlow-IC line caches (per-seed + aggregated within writers across matching seeds!)
    sf_line_groups = defaultdict(list)
    for lp in sorted(cdir.glob("lines__*.pt")):
        name = lp.stem[len("lines__") :]
        if name in ("reference", "emuru", "diffusionpen", "vatrpp", "onedm"):
            continue
        d = torch.load(lp, map_location="cpu", weights_only=False)
        if "writer_hwd_patch" not in d:
            continue  # Skip any stale pre-v2 cache lacking patch-weighted HWD
        obs_lo = [(int(pl["w"]), str(pl["stem"]), str(pl["gt"]).strip()) for pl in d["per_line"]]
        assert obs_lo == expected_line_order, f"Line order mismatch in {lp.name}"
        ed = np.zeros(n_w); ch = np.zeros(n_w); whwd_p = np.zeros(n_w)
        for pl in d["per_line"]:
            wi = w_to_pos[int(pl["w"])]
            ed[wi] += pl["ed"]; ch[wi] += pl["ch"]
        for wi, w in enumerate(writers):
            whwd_p[wi] = float(d["writer_hwd_patch"][str(w)])
        obs_m = {"cer": float(ed.sum() / max(1.0, ch.sum())), "writer_hwd_patch": float(whwd_p.mean())}
        bm = {"cer": ed[boot_idx].sum(1) / np.maximum(1.0, ch[boot_idx].sum(1)), "writer_hwd_patch": whwd_p[boot_idx].mean(1)}
        lines_obs[name] = obs_m
        lines_boot[name] = bm
        lines_table[name] = {**d["summary"], "ci": {k: ci_dict(obs_m[k], bm[k]) for k in bm}}
        gkey = re.sub(r"__s\d+$", "", name)
        sf_line_groups[gkey].append((int(d["summary"]["seed"]), d["summary"], ed, ch, whwd_p))

    lines_table_agg = {}
    for gkey, items in sorted(sf_line_groups.items()):
        items.sort(key=lambda x: x[0])
        ed_a = sum(x[2] for x in items); ch_a = sum(x[3] for x in items)
        wh_a = sum(x[4] for x in items) / len(items)
        sums_a = [x[1] for x in items]
        obs_m = {"cer": float(ed_a.sum() / max(1.0, ch_a.sum())), "writer_hwd_patch": float(wh_a.mean())}
        bm = {"cer": ed_a[boot_idx].sum(1) / np.maximum(1.0, ch_a[boot_idx].sum(1)), "writer_hwd_patch": wh_a[boot_idx].mean(1)}
        agg_name = f"{gkey}__agg"
        lines_obs[agg_name] = obs_m
        lines_boot[agg_name] = bm
        lines_table_agg[gkey] = {
            "n_seeds": len(items),
            "seeds": [x[0] for x in items],
            "hwd_official_mean": round(float(np.mean([s["hwd"] for s in sums_a])), 4),
            "hwd_official_std": round(float(np.std([s["hwd"] for s in sums_a])), 4),
            "bfid_mean": round(float(np.mean([s["bfid"] for s in sums_a])), 2),
            "cer_mean": round(obs_m["cer"], 4),
            "writer_hwd_patch_mean": round(obs_m["writer_hwd_patch"], 4),
            "ci": {k: ci_dict(obs_m[k], bm[k]) for k in bm},
        }

    lines_deltas = {}
    for sfn in sorted(lines_boot):
        if sfn in ("reference", "emuru", "diffusionpen", "vatrpp", "onedm"):
            continue
        if not sfn.startswith(champ_label):
            continue
        for bm_name in ("emuru", "diffusionpen", "vatrpp", "onedm"):
            lines_deltas[f"{sfn}__vs__{bm_name}"] = {
                mk: {
                    "delta": round(float(lines_obs[sfn][mk] - lines_obs[bm_name][mk]), 4),
                    "lo": round(float(np.percentile(lines_boot[sfn][mk] - lines_boot[bm_name][mk], 2.5)), 4),
                    "hi": round(float(np.percentile(lines_boot[sfn][mk] - lines_boot[bm_name][mk], 97.5)), 4),
                    "boot_frac_lt_0": round(float(((lines_boot[sfn][mk] - lines_boot[bm_name][mk]) < 0).mean()), 4),
                }
                for mk in ("writer_hwd_patch", "cer")
            }

    vol.commit()

    # Build 300-dpi publication figures
    figs: dict[str, bytes] = {}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: K-scaling curves (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    curve_specs = [
        ("dp_native5", "DiffusionPen (native, eff. K≤5)", "#d62728", "--", "o"),
        ("dp_raw_mean", "DiffusionPen (raw mean)", "#ff9896", ":", "s"),
        ("dp_norm_rescaled", "DiffusionPen (norm-rescaled)", "#ff7f0e", "-.", "^"),
        ("emuru", "Emuru (1024px strip, eff. K≤6.0)", "#9467bd", "--", "d"),
        (f"{champ_label}_icl_neutral", "StrokeFlow-IC v3-90M ICL (neutral)", "#7f7f7f", ":", "v"),
        (f"{champ_label}_icl_amr072", "StrokeFlow-IC v3-90M ICL (AMR)", "#1f77b4", "-", "o"),
        (f"{champ_label}_lora_amr072", "StrokeFlow-IC v3-90M + LoRA (AMR)", "#2ca02c", "-", "s"),
    ]
    for extra_lbl in sf_labels:
        if extra_lbl != champ_label:
            curve_specs.insert(4, (f"{extra_lbl}_icl_amr072", "StrokeFlow-IC v3-45M -CVL (AMR)", "#17becf", "-.", "P"))
    # Panel A: Official HWD (3-seed mean ± std)
    ax = axes[0, 0]
    for v, lbl, col, ls, mk in curve_specs:
        if v not in word_table:
            continue
        xs = sorted(int(k) for k in word_table[v])
        ys = [word_table[v][str(k)]["hwd_mean"] for k in xs]
        es = [word_table[v][str(k)]["hwd_std"] for k in xs]
        ax.errorbar(xs, ys, yerr=es, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5, capsize=3)
    ax.axhline(ceil_meta["ceilings"]["real_ink_amr072"]["hwd"], color="black", linestyle=":", linewidth=1.2, label="Oracle real ink + AMR ceiling")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Reference sample size K (words)"); ax.set_ylabel("HWD ↓ (lower is better)")
    ax.set_title("(a) Handwriting Distance (HWD) vs. K")
    ax.grid(alpha=0.25)

    # Panel B: Raw TrOCR CER (capped visual readability? Show inset note for Emuru > 1.0)
    ax = axes[0, 1]
    for v, lbl, col, ls, mk in curve_specs:
        if v not in word_table or v == "emuru":
            continue
        xs = sorted(int(k) for k in word_table[v])
        ys = [100 * word_table[v][str(k)]["cer_mean"] for k in xs]
        lo = [100 * word_table[v][str(k)]["ci"]["cer"]["lo"] for k in xs]
        hi = [100 * word_table[v][str(k)]["ci"]["cer"]["hi"] for k in xs]
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.08)
    ax.axhline(100 * ceil_meta["real_cer"], color="black", linestyle="--", linewidth=1.2, label=f"Real IAM human ({100*ceil_meta['real_cer']:.1f}%)")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Reference sample size K (words)"); ax.set_ylabel("TrOCR Word CER (%) ↓")
    ax.set_title("(b) Legibility: TrOCR CER vs. K (Emuru: 120–262%)")
    ax.grid(alpha=0.25)

    # Panel C: Independent HWD VGG-16 49-way writer-ID (writer-level Top-1, raw gallery)
    ax = axes[1, 0]
    for v, lbl, col, ls, mk in curve_specs:
        if v not in word_table:
            continue
        xs = sorted(int(k) for k in word_table[v])
        ys = [100 * word_table[v][str(k)]["ci"]["hwd_raw_wt1"]["mean"] for k in xs]
        lo = [100 * word_table[v][str(k)]["ci"]["hwd_raw_wt1"]["lo"] for k in xs]
        hi = [100 * word_table[v][str(k)]["ci"]["hwd_raw_wt1"]["hi"] for k in xs]
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.08)
    ax.axhline(100 * ceil_meta["ceilings"]["real_ink_amr072"]["hwd_vgg_raw"]["writer_top1"], color="black", linestyle=":", linewidth=1.2, label="Real ink + AMR ceiling")
    ax.axhline(100 * ceil_meta["ceilings"]["real_raw"]["hwd_vgg_raw"]["writer_top1"], color="gray", linestyle="--", linewidth=1.0, label="Real raw pixels ceiling")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Reference sample size K (words)"); ax.set_ylabel("49-Way Writer-ID Top-1 (%) ↑")
    ax.set_title("(c) Independent VGG-16 Writer-ID (Raw Gallery, 10-word pool)")
    ax.grid(alpha=0.25)

    # Panel D: Single-word HWD VGG-16 Top-1 (raw gallery)
    ax = axes[1, 1]
    for v, lbl, col, ls, mk in curve_specs:
        if v not in word_table:
            continue
        xs = sorted(int(k) for k in word_table[v])
        ys = [100 * word_table[v][str(k)]["ci"]["hwd_raw_t1"]["mean"] for k in xs]
        lo = [100 * word_table[v][str(k)]["ci"]["hwd_raw_t1"]["lo"] for k in xs]
        hi = [100 * word_table[v][str(k)]["ci"]["hwd_raw_t1"]["hi"] for k in xs]
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.08)
    ax.axhline(100 * ceil_meta["ceilings"]["real_ink_amr072"]["hwd_vgg_raw"]["top1"], color="black", linestyle=":", linewidth=1.2, label="Real ink + AMR ceiling")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Reference sample size K (words)"); ax.set_ylabel("49-Way Single-Word Top-1 (%) ↑")
    ax.set_title("(d) Independent VGG-16 Single-Word Writer-ID (Raw Gallery)")
    ax.grid(alpha=0.25)

    handles, labels_leg = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    plt.suptitle("fresh49 Unseen IAM-Test Scaling (K = 1 to 50 words, 3 seeds, 95% paired writer bootstrap CIs)", fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    buf = BytesIO(); fig.savefig(buf, format="png", dpi=240, bbox_inches="tight"); plt.close(fig)
    figs["fig_p3_k_scaling_curves.png"] = buf.getvalue()

    if make_grids:
        # Figure 2: fresh49 word visual grid (8 writers, Real | DP-native5 K=50 | Emuru K=50 | SF-v3 ICL Neutral | SF-v3 ICL AMR | SF-v3 LoRA AMR)
        samp_dir = fdir / "samples" / champ_label
        tgt_lookup = {t["idx"]: t for t in manifest["targets"]}
        ref_lookup = {r["idx"]: r for r in manifest["refs"]}
        picks = []
        for w in writers[:SHOWCASE_WRITER_COUNT]:
            for ti in manifest["writer_map"][str(w)]["targets"][:2]:
                if len(tgt_lookup[ti]["gt_text"]) >= 4:
                    picks.append((w, ti, tgt_lookup[ti]["gt_text"]))
                    break
            else:
                ti = manifest["writer_map"][str(w)]["targets"][0]
                picks.append((w, ti, tgt_lookup[ti]["gt_text"]))
            if len(picks) >= 8:
                break

        # Regenerate ONLY those 8 words for DiffusionPen (K=50 native5) and Emuru (K=50)
        dp_imgs, em_imgs = {}, {}
        try:
            import random as _rnd
            from diffusers import AutoencoderKL, DDIMScheduler
            from transformers import CanineModel, CanineTokenizer, AutoModel
            from torchvision.transforms import functional as TF
            sys.path.insert(0, "/opt/DiffusionPen")
            from unet import UNetModel
            if dp_enc is None:
                from feature_extractor import ImageEncoder
                dp_enc = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=False, trainable=False)
                sd = torch.load("/vol/checkpoints/sota/diffusionpen/iam_style_diffusionpen.pth", map_location="cpu", weights_only=False)
                md = dp_enc.state_dict()
                md.update({k: v for k, v in sd.items() if k in md and md[k].shape == v.shape})
                dp_enc.load_state_dict(md); dp_enc.to("cuda").eval()
            tok = CanineTokenizer.from_pretrained("google/canine-c")
            tenc = torch.nn.DataParallel(CanineModel.from_pretrained("google/canine-c").to("cuda").eval(), device_ids=[0])
            args = SimpleNamespace(device="cuda", model_name="diffusionpen", img_feat=True, interpolation=False, latent=True, color=True, img_size=(64, 256), mix_rate=None, unet="unet_latent")
            unet = UNetModel(image_size=(64, 256), in_channels=4, model_channels=320, out_channels=4, num_res_blocks=1, attention_resolutions=(1, 1), channel_mult=(1, 1), num_heads=4, num_classes=339, context_dim=320, vocab_size=79, text_encoder=tenc, args=args)
            unet = torch.nn.DataParallel(unet, device_ids=[0]).to("cuda").eval()
            unet.load_state_dict(torch.load("/vol/checkpoints/sota/diffusionpen/ema_ckpt.pt", map_location="cpu", weights_only=False), strict=True)
            vae = AutoencoderKL.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="vae").to("cuda").eval()
            ddim = DDIMScheduler.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="scheduler")
            ddim.set_timesteps(50)
            torch.manual_seed(42); rr = _rnd.Random(42 + 50 * 997)
            s_feats = []
            for w, _, _ in picks:
                r5 = rr.sample(manifest["writer_map"][str(w)]["refs"][:50], 5)
                s_feats.append(_dp_features([Image.open(BytesIO(jpegs[i])).convert("RGB") for i in r5], dp_enc))
            sb = torch.cat(s_feats, dim=0).to("cuda")
            tt_in = tok([gt for _, _, gt in picks], padding="max_length", truncation=True, return_tensors="pt", max_length=40).to("cuda")
            x = torch.randn((len(picks), 4, 8, 32), device="cuda")
            lbls = torch.zeros(len(picks), dtype=torch.long, device="cuda")
            with torch.no_grad():
                for st in ddim.timesteps:
                    tv = torch.full((len(picks),), int(st.item()), dtype=torch.long, device="cuda")
                    with torch.autocast("cuda", dtype=torch.float16):
                        eps = unet(x, tv, tt_in, lbls, original_images=None, mix_rate=None, style_extractor=sb)
                    x = ddim.step(eps.float(), st, x).prev_sample
                dec = ((vae.decode(x / 0.18215).sample / 2 + 0.5).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            for (w, ti, _), arr in zip(picks, dec):
                dp_imgs[ti] = _tight_crop_horiz(Image.fromarray(arr))[0]
            del unet, vae, tenc; torch.cuda.empty_cache()

            emuru = AutoModel.from_pretrained("blowing-up-groundhogs/emuru", trust_remote_code=True).to("cuda").eval()
            torch.manual_seed(42)
            for w, ti, gt in picks:
                crops, txts, cw = [], [], 0
                for i in manifest["writer_map"][str(w)]["refs"][:50]:
                    im = Image.open(BytesIO(jpegs[i])).convert("RGB")
                    im = im.resize((max(1, im.width * 64 // im.height), 64), Image.Resampling.LANCZOS)
                    add = im.width + (18 if crops else 0)
                    if crops and cw + add > 1024:
                        break
                    crops.append(im); txts.append(ref_lookup[i]["trocr_text"]); cw += add
                strip = Image.new("RGB", (max(8, cw), 64), "white")
                xx = 0
                for im in crops:
                    strip.paste(im, (xx, 0)); xx += im.width + 18
                st_t = TF.normalize(TF.to_tensor(strip), [0.5], [0.5]).to("cuda")
                with torch.no_grad():
                    out_im = emuru.generate(style_text=" ".join(txts), gen_text=gt, style_img=st_t, max_new_tokens=48)
                em_imgs[ti] = _tight_crop_horiz(out_im)[0]
            del emuru; torch.cuda.empty_cache()
        except Exception as exc:
            print(f"Warning: could not regenerate showcase DP/Emuru words: {exc}", flush=True)

        def _err_tile(msg: str):
            from PIL import ImageDraw
            im = Image.new("RGB", (140, 64), (255, 224, 224))
            ImageDraw.Draw(im).text((8, 24), msg, fill=(180, 0, 0))
            return im

        k_show = max(ks) if ks else 50
        icl_a_dir = samp_dir / f"{champ_label}_icl_amr072__k{k_show}__s42"
        icl_n_dir = samp_dir / f"{champ_label}_icl_neutral__k{k_show}__s42"
        lora_a_dir = samp_dir / f"{champ_label}_lora_amr072__k{k_show}__s42"
        if picks and icl_a_dir.exists() and icl_n_dir.exists():
            has_lora_samp = lora_a_dir.exists()
            cols = ["Real (GT)", "DP native5 (eff. 5/50)*", "Emuru (eff. ≤6.0)*", f"SF-IC v3 ICL (neutral)", f"SF-IC v3 ICL (AMR)"]
            if has_lora_samp:
                cols.append("SF-IC v3 LoRA (AMR)")
            fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.6 * len(cols), 1.15 * len(picks)), squeeze=False)
            for ri, (w, ti, gt) in enumerate(picks):
                row_ims = [
                    Image.open(BytesIO(jpegs[ti])).convert("RGB"),
                    dp_imgs.get(ti, _err_tile("DP REGEN ERR")),
                    em_imgs.get(ti, _err_tile("EM REGEN ERR")),
                    Image.open(icl_n_dir / f"w{w:04d}_t{ti}.png").convert("RGB"),
                    Image.open(icl_a_dir / f"w{w:04d}_t{ti}.png").convert("RGB"),
                ]
                if has_lora_samp:
                    row_ims.append(Image.open(lora_a_dir / f"w{w:04d}_t{ti}.png").convert("RGB"))
                for ci, im in enumerate(row_ims):
                    ax = axes[ri, ci]
                    ax.imshow(im); ax.axis("off")
                    if ri == 0:
                        ax.set_title(cols[ci], fontsize=9, fontweight="bold")
                    if ci == 0:
                        ax.text(-0.04, 0.5, f"w{w}\n{gt!r}", transform=ax.transAxes, ha="right", va="center", fontsize=8)
            plt.suptitle(f"fresh49 Unseen IAM-Test Words (K={k_show} budget, seed 42; *baseline tiles regenerated with same K=50 protocol)", fontsize=10.5, fontweight="bold")
            plt.tight_layout(rect=[0.06, 0, 1, 0.96])
            buf = BytesIO(); fig.savefig(buf, format="png", dpi=240, bbox_inches="tight"); plt.close(fig)
            figs["fig_p3_fresh49_words.png"] = buf.getvalue()

        # Figure 3: K progression strip (dynamic headers, squeeze=False, only existing seed-42 K dirs)
        avail_ks = [k for k in sorted(ks) if (samp_dir / f"{champ_label}_icl_amr072__k{k}__s42").exists()]
        k_picks = picks[:5]
        if k_picks and avail_ks:
            headers = ["Real (GT)"] + [f"K = {k}" for k in avail_ks]
            fig, axes = plt.subplots(len(k_picks), len(headers), figsize=(2.25 * len(headers), 1.15 * len(k_picks)), squeeze=False)
            for ri, (w, ti, gt) in enumerate(k_picks):
                ims = [Image.open(BytesIO(jpegs[ti])).convert("RGB")] + [
                    Image.open(samp_dir / f"{champ_label}_icl_amr072__k{k}__s42" / f"w{w:04d}_t{ti}.png").convert("RGB")
                    for k in avail_ks
                ]
                for ci, im in enumerate(ims):
                    ax = axes[ri, ci]; ax.imshow(im); ax.axis("off")
                    if ri == 0:
                        ax.set_title(headers[ci], fontsize=9, fontweight="bold")
                    if ci == 0:
                        ax.text(-0.04, 0.5, f"w{w}\n{gt!r}", transform=ax.transAxes, ha="right", va="center", fontsize=8)
            plt.suptitle(f"StrokeFlow-IC v3 (0-shot ICL + AMR) Scaling Across K = {avail_ks[0]} → {avail_ks[-1]} Words", fontsize=11, fontweight="bold")
            plt.tight_layout(rect=[0.06, 0, 1, 0.96])
            buf = BytesIO(); fig.savefig(buf, format="png", dpi=240, bbox_inches="tight"); plt.close(fig)
            figs["fig_p3_k_progression.png"] = buf.getvalue()

        # Figure 4: Official aimagelab/HWD iam_lines visual grid (4 distinct writers)
        lsamp_dir = fdir / "samples" / f"{champ_label}_lines"
        dn_tag = f"lines__{champ_label}_icl_direct_neutral__k50__s42"
        wca_tag = f"lines__{champ_label}_icl_wordcomp_amr072__k50__s42"
        wcn_tag = f"lines__{champ_label}_icl_wordcomp_neutral__k50__s42"
        if (lsamp_dir / dn_tag).exists() and (lsamp_dir / wca_tag).exists() and (lsamp_dir / wcn_tag).exists():
            stems = sorted(p.stem for p in (lsamp_dir / wcn_tag).glob("*.png"))[:4]
            it_map = {it["stem"]: it for it in selected_lines}
            zips = {m: zipfile.ZipFile(ldir / f"iam_lines__{m}.zip") for m in ("reference", "emuru", "diffusionpen", "vatrpp", "onedm")}
            zsets = {m: set(zf.namelist()) for m, zf in zips.items()}

            def get_z_img(m, it):
                zk = f"{m}/{it['rel']}"
                if zk not in zsets[m]:
                    zk = next(n for n in zsets[m] if Path(n).stem == it["stem"] and n.endswith(".png"))
                return Image.open(BytesIO(zips[m].read(zk))).convert("RGB")

            row_labels = [
                "Real (IAM)",
                "Emuru (pub. ZIP)*",
                "DiffusionPen (pub.)*",
                "VATr++ (pub.)*",
                "SF-IC v3 (direct, neutral)",
                "SF-IC v3 (word-comp, AMR)",
                "SF-IC v3 (word-comp, neutral)",
            ]
            n_r = len(row_labels)
            if stems:
                fig, axes = plt.subplots(len(stems) * n_r, 1, figsize=(13.5, 0.56 * len(stems) * n_r), squeeze=False)
                axes_flat = axes[:, 0]
                for si, st in enumerate(stems):
                    it = it_map[st]
                    l_ims = [
                        get_z_img("reference", it),
                        get_z_img("emuru", it),
                        get_z_img("diffusionpen", it),
                        get_z_img("vatrpp", it),
                        Image.open(lsamp_dir / dn_tag / f"{st}.png").convert("RGB"),
                        Image.open(lsamp_dir / wca_tag / f"{st}.png").convert("RGB"),
                        Image.open(lsamp_dir / wcn_tag / f"{st}.png").convert("RGB"),
                    ]
                    for ri, (rl, im) in enumerate(zip(row_labels, l_ims)):
                        ax = axes_flat[si * n_r + ri]
                        ax.imshow(im); ax.axis("off")
                        ax.text(-0.01, 0.5, rl, transform=ax.transAxes, ha="right", va="center", fontsize=8, fontweight="bold" if ri == 0 else "normal")
                        if ri == 0:
                            ax.set_title(f"w{it['writer_id']} ({st}): {it['gt_text']!r}", fontsize=8.5, loc="left", pad=2)
                for zf in zips.values():
                    zf.close()
                plt.suptitle("Official aimagelab/HWD iam_lines (Unseen fresh49 Writers; SF-IC K=50, *published ZIPs have uncontrolled ref budgets)", fontsize=10.5, fontweight="bold")
                plt.tight_layout(rect=[0.12, 0, 1, 0.98])
                buf = BytesIO(); fig.savefig(buf, format="png", dpi=220, bbox_inches="tight"); plt.close(fig)
                figs["fig_p3_iam_lines.png"] = buf.getvalue()

    report = {
        "n_writers": n_w,
        "n_boot": n_boot,
        "seeds": seeds,
        "ks": ks,
        "champ_label": champ_label,
        "real_cer": ceil_meta["real_cer"],
        "real_cer_strip": ceil_meta["real_cer_strip"],
        "matched_subset_n": len(valid_tgt_idxs),
        "word_table": word_table,
        "matched_subset": matched_subset,
        "paired_deltas": paired_deltas,
        "lines_table": lines_table,
        "lines_table_agg": lines_table_agg,
        "lines_deltas": lines_deltas,
        "notes": {
            "word_hwd_bootstrap": "writer_hwd_img_proxy is equal-image-weight mean VGG-16 writer Euclidean distance, distinct from patch-weighted official HWDScore (reported as hwd_official_mean ± std; e.g., 0.9617 proxy vs 1.1010 official on real_ink_amr072).",
            "line_hwd_bootstrap": "writer_hwd_patch uses exact patch-sum/patch-count pooling per writer matching official HWDScore.",
            "boot_frac_lt_0": "Fraction of 1,000 paired writer-level bootstrap draws with delta < 0 (bootstrap sign fraction, not a calibrated p-value).",
            "amr_gallery": "AMR-rendered gallery uses oracle GT transcripts on the disjoint 10-word gallery; diagnostic only — independent raw-gallery HWD VGG-16 is primary.",
        },
    }
    (fdir / "stage3_3_analysis.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    return report, figs


@app.local_entrypoint()
def main(
    mode: str = "words",
    label: str = "sf_v3_champ",
    ckpt_path: str = "",
    cfg_text: float = 1.5,
    cfg_style: float = 2.5,
    nfe: int = 40,
    solver: str = "euler",
    max_refs: int = 0,
    nib_scale: float = 0.72,
    ks: str = "1,5,15,25,50",
    seeds: str = "42,100,2026",
    run_lora: bool = True,
    lora_ks: str = "5,15,25,50",
    lora_targets: str = "ref_kv,proj",
    lora_rank: int = 8,
    lora_steps: int = 100,
    lora_lr: float = 0.0003,
    lora_anchor: float = 0.5,
    lora_prior: float = 0.05,
    line_ks: str = "5,15,50",
    line_seeds: str = "42",
    run_lora_lines: bool = False,
    lora_line_ks: str = "50",
    max_chunk_chars: int = 44,
    space_gap: float = 1.05,
    sf_labels: str = "",
    champ_label: str = "",
    n_boot: int = 1000,
    make_grids: bool = True,
):
    out_dir = ROOT / "outputs" / "stage3_3"
    out_dir.mkdir(parents=True, exist_ok=True)
    k_list = [int(x) for x in ks.split(",") if x.strip()]
    s_list = [int(x) for x in seeds.split(",") if x.strip()]
    lk_list = [int(x) for x in lora_ks.split(",") if x.strip()] if run_lora else []
    lt_list = [x.strip() for x in lora_targets.split(",") if x.strip()]

    if mode == "words":
        assert ckpt_path, "--ckpt-path is required for mode=words"
        futs = [
            (
                s,
                run_sf_words_seed.spawn(
                    label,
                    ckpt_path,
                    s,
                    ks=k_list,
                    cfg_text=cfg_text,
                    cfg_style=cfg_style,
                    nfe=nfe,
                    solver=solver,
                    max_refs=max_refs,
                    nib_scale=nib_scale,
                    run_lora_ks=lk_list,
                    lora_targets=lt_list,
                    lora_rank=lora_rank,
                    lora_steps=lora_steps,
                    lora_lr=lora_lr,
                    lora_anchor=lora_anchor,
                    lora_prior=lora_prior,
                    write_gallery=(si == 0),
                ),
            )
            for si, s in enumerate(s_list)
        ]
        merged = {}
        meta = {}
        for s, fut in futs:
            res = fut.get()
            merged.update(res["results"])
            meta[str(s)] = res["ref_pool_stats"]
        (out_dir / f"{label}_words_summary.json").write_text(json.dumps({"results": merged, "ref_pool_stats": meta}, indent=2) + "\n")
        print(f"Saved {out_dir / f'{label}_words_summary.json'} ({len(merged)} entries)")

    elif mode == "lines":
        assert ckpt_path, "--ckpt-path is required for mode=lines"
        lnk = [int(x) for x in line_ks.split(",") if x.strip()]
        lns = [int(x) for x in line_seeds.split(",") if x.strip()]
        ln_lora = [int(x) for x in lora_line_ks.split(",") if x.strip()] if run_lora_lines else []
        res = run_sf_lines.remote(
            label,
            ckpt_path,
            line_ks=lnk,
            seeds=lns,
            cfg_text=cfg_text,
            cfg_style=cfg_style,
            nfe=nfe,
            solver=solver,
            max_refs=max_refs,
            max_chunk_chars=max_chunk_chars,
            space_gap=space_gap,
            nib_scale=nib_scale,
            run_lora_ks=ln_lora,
            lora_targets=lt_list,
            lora_rank=lora_rank,
            lora_steps=lora_steps,
            lora_lr=lora_lr,
            lora_anchor=lora_anchor,
            lora_prior=lora_prior,
        )
        (out_dir / f"{label}_lines_summary.json").write_text(json.dumps(res, indent=2) + "\n")
        print(f"Saved {out_dir / f'{label}_lines_summary.json'} ({len(res['results'])} entries)")

    elif mode == "analyze":
        lbls = [x.strip() for x in (sf_labels or label).split(",") if x.strip()]
        clbl = champ_label or lbls[0]
        report, figs = analyze_and_plot.remote(lbls, clbl, n_boot=n_boot, seeds=s_list, ks=k_list, make_grids=make_grids)
        (out_dir / "stage3_3_analysis.json").write_text(json.dumps(report, indent=2) + "\n")
        for fname, data in figs.items():
            (out_dir / fname).write_bytes(data)
            print(f"Saved {out_dir / fname} ({len(data)//1024} KB)")
        print("Stage 3.3 analysis & figures COMPLETE!")
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
