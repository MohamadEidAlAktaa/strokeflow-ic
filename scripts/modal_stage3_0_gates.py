"""Stage 3.0 gates: (1) L4 length-bucketed InkSight + AMR HWD<=0.5 sanity check, (2) complete official HWD/TrOCR leaderboard."""

from __future__ import annotations

import json
import re
import time
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-stage3-0-gates")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

# Reuse exact cached PyTorch + HWD image stack from modal_stage3_setup.py (only add pymupdf/svgwrite/pyyaml)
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
    .env(
        {
            "HF_HOME": "/vol/cache/hf",
            "TORCH_HOME": "/vol/cache/torch",
            "PYTHONPATH": "/app/src",
            "MPLBACKEND": "Agg",
        }
    )
    .add_local_dir(ROOT / "src", "/app/src", ignore=["**/__pycache__/**"])
)

# Reuse exact cached TF 2.17 InkSight image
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
    import numpy as np
    from PIL import Image

    rgb = pil_img.convert("RGB")
    gray = np.asarray(rgb).mean(axis=2)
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


def _detokenize_to_orig(text: str, meta):
    x0, y0, ratio, dx, dy = meta
    tokens = [int(m) for m in _TOKEN_RE.findall(text)]
    stride = 225
    start_tok = 450
    strokes, cur = [], []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == start_tok:
            if cur:
                strokes.append(cur)
                cur = []
            i += 1
        elif i + 1 < n and tokens[i + 1] != start_tok:
            x, y = tok, tokens[i + 1] - stride
            if 0 <= x <= 224 and 0 <= y <= 224:
                cur.append([round((x - dx) / ratio + x0, 2), round((y - dy) / ratio + y0, 2)])
            i += 2
        else:
            i += 1
    if cur:
        strokes.append(cur)
    return strokes


@app.function(image=torch_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=600)
def build_amr_gate_subset(n_writers: int = 20, eval_per_writer: int = 20, ref_per_writer: int = 10) -> dict:
    """Pick 20 IAM-train writers (20 eval words + 10 disjoint profile-ref words each) and sort eval by char length."""
    import random
    import torch

    out_dir = VOL / "data" / "iam" / "amr_gate"
    if (out_dir / "manifest.json").exists():
        manifest = json.loads((out_dir / "manifest.json").read_text())
        if len(manifest["eval_items"]) == n_writers * eval_per_writer:
            print("Reusing cached AMR gate manifest", flush=True)
            return manifest

    data = torch.load("/vol/data/iam/train_word_IAM.pt", map_location="cpu", weights_only=False)
    by_writer = defaultdict(list)
    for idx, (img, text, wid, path) in enumerate(data):
        t = str(text).strip()
        if len(t) >= 2 and any(c.isalnum() for c in t):
            by_writer[int(wid)].append((idx, t))
    eligible = sorted([w for w, items in by_writer.items() if len(items) >= eval_per_writer + ref_per_writer])
    rng = random.Random(42)
    chosen = rng.sample(eligible, n_writers)
    eval_items, ref_map = [], {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for wid in chosen:
        pool = list(by_writer[wid])
        rng.shuffle(pool)
        refs = pool[:ref_per_writer]
        evals = pool[ref_per_writer : ref_per_writer + eval_per_writer]
        ref_map[str(wid)] = [idx for idx, _ in refs]
        for idx, t in evals:
            img = data[idx][0].convert("RGB")
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=95)
            p = out_dir / "jpegs" / f"train_{idx}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(buf.getvalue())
            eval_items.append({"id": f"train_{idx}", "idx": idx, "writer_id": wid, "text": t, "jpeg_path": str(p)})
    # Sort by length for length-bucketed InkSight batching!
    eval_items.sort(key=lambda x: len(x["text"]))
    manifest = {"writers": chosen, "eval_items": eval_items, "ref_map": ref_map}
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    vol.commit()
    print(f"Prepared {len(eval_items)} eval words across {n_writers} IAM-train writers", flush=True)
    return manifest


@app.function(image=inksight_image, gpu="L4", volumes={"/vol": vol}, timeout=1800)
def derender_gate_l4(eval_items: list[dict], batch_size: int = 32) -> dict:
    """Derender length-sorted IAM-train gate words on L4 ($0.80/h) to benchmark words/$ and save strokes."""
    import tensorflow as tf
    import tensorflow_text  # noqa: F401
    from PIL import Image

    out_path = Path("/vol/data/iam/amr_gate/strokes.jsonl")
    if out_path.exists() and sum(1 for _ in out_path.open()) == len(eval_items):
        print("Reusing cached AMR gate strokes.jsonl", flush=True)
        return {"cached": True, "n": len(eval_items)}

    print(f"L4 GPUs: {tf.config.list_physical_devices('GPU')}, n={len(eval_items)}, bs={batch_size}", flush=True)
    model = tf.saved_model.load("/vol/checkpoints/sota/inksight_small_p")
    cf = model.signatures["serving_default"]

    def run_batch(jpegs, prompts):
        out = cf(
            input_text=tf.constant(prompts, dtype=tf.string),
            **{"image/encoded": tf.reshape(tf.constant(jpegs, dtype=tf.string), (-1, 1))},
        )
        raw = out["output_0"].numpy()
        return [raw[i][0].decode("utf-8", errors="replace") for i in range(len(prompts))]

    prepared = []
    for it in eval_items:
        img = Image.open(it["jpeg_path"])
        padded, meta = _tight_crop_and_pad(img)
        buf = BytesIO()
        padded.save(buf, format="JPEG", quality=95)
        prepared.append((it, buf.getvalue(), meta, f"Derender the ink: {it['text']}"))

    # Pad last batch to exact batch_size so XLA compiles only ONCE!
    t_start = time.perf_counter()
    t_warm = None
    results = []
    empty = fb = 0
    for b_idx, start in enumerate(range(0, len(prepared), batch_size)):
        chunk = prepared[start : start + batch_size]
        real_len = len(chunk)
        if real_len < batch_size:
            chunk = chunk + [chunk[-1]] * (batch_size - real_len)
        bt0 = time.perf_counter()
        outs = run_batch([c[1] for c in chunk], [c[3] for c in chunk])
        bdt = time.perf_counter() - bt0
        if b_idx == 0:
            t_warm = time.perf_counter()
        for (it, jpg224, meta, _), raw_txt in zip(chunk[:real_len], outs[:real_len]):
            strokes = _detokenize_to_orig(raw_txt, meta)
            if not strokes:
                fb_txt = run_batch([jpg224] * batch_size, ["Derender the ink."] * batch_size)[0]
                strokes = _detokenize_to_orig(fb_txt, meta)
                if strokes:
                    fb += 1
                else:
                    empty += 1
            results.append({"id": it["id"], "idx": it["idx"], "writer_id": it["writer_id"], "text": it["text"], "strokes": strokes})
        print(f"  batch {b_idx+1}: {len(results)}/{len(prepared)} ({real_len/bdt:.2f} w/s, bdt={bdt:.1f}s)", flush=True)

    total_s = time.perf_counter() - t_start
    steady_s = time.perf_counter() - (t_warm or t_start)
    steady_n = max(0, len(prepared) - batch_size)
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    stats = {
        "gpu": "L4",
        "n": len(results),
        "batch_size": batch_size,
        "total_s": round(total_s, 1),
        "steady_words_per_sec": round(steady_n / max(steady_s, 1e-6), 3) if steady_n else 0.0,
        "overall_words_per_sec": round(len(results) / max(total_s, 1e-6), 3),
        "empty": empty,
        "fallback": fb,
    }
    print("L4 InkSight stats:", json.dumps(stats), flush=True)
    return stats


def _batched_trocr_cer(img_paths_and_texts: list[tuple[Path, str]], processor, model, batch_size: int = 128, max_new_tokens: int = 32) -> float:
    from concurrent.futures import ThreadPoolExecutor
    import editdistance
    import torch
    from PIL import Image

    edits = chars = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(img_paths_and_texts), batch_size):
            chunk = img_paths_and_texts[start : start + batch_size]
            imgs = list(pool.map(lambda item: Image.open(item[0]).convert("RGB"), chunk))
            px = processor(images=imgs, return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
            with torch.no_grad():
                ids = model.generate(px, max_new_tokens=max_new_tokens, num_beams=1, use_cache=True)
            preds = processor.batch_decode(ids, skip_special_tokens=True)
            for (_, gt), pred in zip(chunk, preds):
                gt_s, pr_s = gt.strip(), pred.strip()
                edits += editdistance.eval(pr_s, gt_s)
                chars += max(1, len(gt_s))
    return edits / max(1, chars)


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=900)
def score_amr_gate_only(manifest: dict) -> tuple[dict, bytes]:
    """Run the 400-word AMR sanity gate + stall outlier audit entirely on local SSD (~30s)."""
    import shutil
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from hwd.datasets import FolderDataset
    from hwd.scores import BFIDScore, HWDScore

    from handwriting.data.derender_filter import check_derender_quality, smooth_savgol_strokes
    from handwriting.eval.amr import estimate_amr_profile, format_iam_canvas, render_amr
    from handwriting.eval.renderer import render_neutral

    hwd_m = HWDScore(height=32)
    bfid_m = BFIDScore(height=32)
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()

    vol.reload()
    data = torch.load("/vol/data/iam/train_word_IAM.pt", map_location="cpu", weights_only=False)
    strokes_rows = [json.loads(line) for line in open("/vol/data/iam/amr_gate/strokes.jsonl")]

    # Audit point-count outliers (why did some batches hit 65.7s?)
    pt_counts = [(sum(len(s) for s in r["strokes"]), len(r["strokes"]), r["text"], r["id"]) for r in strokes_rows]
    pt_counts.sort(reverse=True)
    outliers = [{"pts": p, "strokes": ns, "text": t, "id": rid} for p, ns, t, rid in pt_counts[:15]]
    print("Top 10 longest InkSight traces:", json.dumps(outliers[:10]), flush=True)

    profiles = {}
    for wid_s, ref_idxs in manifest["ref_map"].items():
        ref_imgs = [data[i][0] for i in ref_idxs]
        profiles[int(wid_s)] = estimate_amr_profile(ref_imgs, target_height=64, velocity_beta=0.3)

    work = Path("/tmp/amr_eval")
    if work.exists():
        shutil.rmtree(work)
    modes = ("real_tight", "real_ref", "real_256", "raw_1px", "amr_tight", "amr_orig_xy", "amr_256")
    for m in modes:
        (work / m).mkdir(parents=True)

    # Save the 10 disjoint real reference words per writer to measure true real-vs-real HWD floor
    for wid_s, ref_idxs in manifest["ref_map"].items():
        wid = int(wid_s)
        wdir = work / "real_ref" / f"w{wid:04d}"
        wdir.mkdir(exist_ok=True)
        for ri in ref_idxs:
            rp = data[ri][0].convert("RGB")
            arr = np.asarray(rp)
            cols = np.flatnonzero(arr.mean(axis=2).min(axis=0) < 252)
            rt = rp.crop((int(cols[0]), 0, int(cols[-1]) + 1, rp.height)) if len(cols) >= 4 else rp
            rt.save(wdir / f"ref_{ri}.png")

    pairs_by_mode = {m: [] for m in modes}
    grid_rows = []
    geom_pass = 0
    dropped_stall = 0
    for r_idx, row in enumerate(strokes_rows):
        wid = int(row["writer_id"])
        idx = int(row["idx"])
        text = row["text"]
        n_pts = sum(len(s) for s in row["strokes"])
        if n_pts >= 480 and n_pts / max(1, len(text)) > 50:
            dropped_stall += 1
            continue
        real_pil = data[idx][0].convert("RGB")
        arr = np.asarray(real_pil)
        gray = arr.mean(axis=2)
        cols = np.flatnonzero(gray.min(axis=0) < 252)
        c0 = int(cols[0]) if len(cols) >= 4 else 0
        c1 = int(cols[-1]) + 1 if len(cols) >= 4 else real_pil.width
        real_tight = real_pil.crop((c0, 0, c1, real_pil.height))

        pts_list = []
        for s in row["strokes"]:
            if not s:
                continue
            a = np.asarray(s, dtype=np.float32)
            pen = np.zeros((len(a), 1), dtype=np.float32)
            pen[-1, 0] = 1.0
            pts_list.append(np.hstack([a, pen]))
        if not pts_list:
            continue
        pts_px = np.vstack(pts_list)
        if check_derender_quality(arr, pts_px, text)["passed"]:
            geom_pass += 1
        pts_sm = smooth_savgol_strokes(pts_px, window=5, polyorder=2)
        pts_yup = pts_sm.copy()
        pts_yup[:, 1] = -pts_yup[:, 1]

        prof = profiles[wid]
        raw_img = Image.fromarray(render_neutral(pts_yup, height=64, line_width=1.5, pad=4)).convert("RGB")
        amr_tight = Image.fromarray(render_amr(pts_yup, prof, height=64, pad=2, supersample=4, seed=r_idx))
        # Direct pixel-aligned AMR (preserving exact IAM vertical scale/padding!)
        from PIL import ImageDraw
        from scipy import ndimage as ndi
        from handwriting.schema import stroke_slices
        tw, th = real_tight.size
        ss = 4
        canvas = Image.new("RGB", (tw * ss, th * ss), prof.bg_rgb)
        draw = ImageDraw.Draw(canvas)
        w0 = prof.nib_width_px
        if prof.nib_rel_xheight > 0:
            xh = float(np.percentile(pts_sm[:, 1], 85) - np.percentile(pts_sm[:, 1], 15))
            if xh >= 6.0:
                w0 = float(np.clip(prof.nib_rel_xheight * xh, 1.0, 12.0))
        fill = tuple(int(v) for v in prof.ink_rgb)
        for sl in stroke_slices(pts_sm[:, 2]):
            seg = pts_sm[sl, :2]
            coords = [(float((x - c0 + 0.5) * ss - 0.5), float((y + 0.5) * ss - 0.5)) for x, y in seg]
            rad = max(0.0, w0 * ss - 1.0) / 2.0
            for ci, (cx, cy) in enumerate(coords):
                draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=fill)
                if ci:
                    draw.line([coords[ci - 1], (cx, cy)], fill=fill, width=max(1, round(w0 * ss)))
        oa = np.asarray(canvas.resize((tw, th), Image.Resampling.LANCZOS), dtype=float)
        sig = float(np.sqrt(max(0.0, prof.edge_psf_sigma**2 - 0.45**2)))
        if sig > 0.05:
            oa = ndi.gaussian_filter(oa, sigma=(sig, sig, 0))
        oa += np.random.default_rng(r_idx).normal(0, prof.bg_std, oa.shape)
        amr_orig_xy = Image.fromarray(np.clip(oa, 0, 255).astype(np.uint8))
        amr_256 = format_iam_canvas(amr_tight, height=64, max_width=256)

        for m, im in [("real_tight", real_tight), ("real_256", real_pil), ("raw_1px", raw_img), ("amr_tight", amr_tight), ("amr_orig_xy", amr_orig_xy), ("amr_256", amr_256)]:
            wdir = work / m / f"w{wid:04d}"
            wdir.mkdir(exist_ok=True)
            p = wdir / f"{row['id']}.png"
            im.save(p)
            pairs_by_mode[m].append((p, text))
        if len(grid_rows) < 12 and r_idx % max(1, len(strokes_rows) // 12) == 0:
            grid_rows.append((text, prof.nib_width_px, real_tight, amr_tight, amr_orig_xy))

    real_tight_ds = FolderDataset(str(work / "real_tight"))
    real_ref_ds = FolderDataset(str(work / "real_ref"))
    real_256_ds = FolderDataset(str(work / "real_256"))
    real_cer = _batched_trocr_cer(pairs_by_mode["real_tight"], processor, trocr)
    amr_report = {
        "n_rendered": len(pairs_by_mode["real_tight"]),
        "dropped_stall": dropped_stall,
        "geom_pass": geom_pass,
        "real_tight_cer": round(real_cer, 4),
        "real_eval_vs_real_ref_hwd": round(float(hwd_m(real_tight_ds, real_ref_ds)), 4),
        "outliers": outliers[:10],
    }
    for m, ref_ds in [("raw_1px", real_tight_ds), ("amr_tight", real_tight_ds), ("amr_orig_xy", real_tight_ds), ("amr_256", real_256_ds)]:
        ds = FolderDataset(str(work / m))
        cer = _batched_trocr_cer(pairs_by_mode[m], processor, trocr)
        amr_report[m] = {
            "hwd": round(float(hwd_m(ds, ref_ds)), 4),
            "hwd_vs_disjoint_ref": round(float(hwd_m(ds, real_ref_ds)), 4) if m != "amr_256" else None,
            "bfid": round(float(bfid_m(ds, ref_ds)), 4),
            "cer_trocr": round(cer, 4),
            "delta_cer": round(cer - real_cer, 4),
        }
    print("AMR Sanity Gate:", json.dumps(amr_report, indent=2), flush=True)

    fig, axes = plt.subplots(len(grid_rows), 3, figsize=(10.5, 1.25 * len(grid_rows)))
    for i, (text, nib, r_im, raw_im, amr_im) in enumerate(grid_rows):
        for j, (im, title) in enumerate([(r_im, f"Real: {text!r}"), (raw_im, f"AMR v2 tight"), (amr_im, f"AMR v2 orig XY")]):
            axes[i, j].imshow(im)
            axes[i, j].set_title(title, fontsize=8)
            axes[i, j].axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return amr_report, buf.getvalue()


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=900)
def score_official_hwd_suite(suite: str, models: list[str]) -> dict:
    """Download & unzip official HWD suite on local /tmp SSD (100x faster than FUSE) and score HWD+BFID+TrOCR."""
    import shutil
    import urllib.request
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from hwd.datasets import FolderDataset
    from hwd.scores import BFIDScore, HWDScore

    base = Path("/tmp/hwd_bench") / suite
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    release_url = "https://github.com/aimagelab/HWD/releases/download/generated"

    def ensure_zip(name: str) -> Path:
        folder = base / name
        zpath = base / f"{name}.zip"
        urllib.request.urlretrieve(f"{release_url}/{name}.zip", zpath)
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(folder)
        children = [p for p in folder.iterdir() if p.name != "__MACOSX"]
        if len(children) == 1 and children[0].is_dir() and not (folder / "transcriptions.json").exists():
            sub = children[0]
            tmp = base / f"{name}__tmp"
            sub.rename(tmp)
            shutil.rmtree(folder)
            tmp.rename(folder)
        zpath.unlink(missing_ok=True)
        return folder

    hwd_m = HWDScore(height=32)
    bfid_m = BFIDScore(height=32)
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()
    max_tok = 64 if "lines" in suite else 24

    ref_dir = ensure_zip(f"{suite}__reference")
    ref_ds = FolderDataset(str(ref_dir))
    sample_img = next(ref_dir.rglob("*.png"), None)
    print(f"[{suite}] n={len(ref_ds)} sample_size={Image.open(sample_img).size if sample_img else None}", flush=True)

    res = {}
    ref_cer = None
    for mname in models:
        t0 = time.perf_counter()
        mdir = ref_dir if mname == "reference" else ensure_zip(f"{suite}__{mname}")
        ds = ref_ds if mname == "reference" else FolderDataset(str(mdir))
        row = {"n": len(ds)}
        if mname == "reference":
            row["hwd"] = 0.0
            row["bfid"] = 0.0
        else:
            row["hwd"] = round(float(hwd_m(ds, ref_ds)), 4)
            row["bfid"] = round(float(bfid_m(ds, ref_ds)), 4)
        tf_path = mdir / "transcriptions.json"
        if tf_path.exists():
            mapping = json.loads(tf_path.read_text())
            pairs = [(mdir / k, v) for k, v in mapping.items() if (mdir / k).exists()]
            cer = _batched_trocr_cer(pairs, processor, trocr, batch_size=128 if "words" in suite else 64, max_new_tokens=max_tok)
            row["cer_trocr"] = round(cer, 4)
            if mname == "reference":
                ref_cer = cer
            if ref_cer is not None:
                row["delta_cer"] = round(cer - ref_cer, 4)
        row["elapsed_s"] = round(time.perf_counter() - t0, 1)
        res[mname] = row
        print(f"  {suite}/{mname:18s}: {row}", flush=True)
        if mname != "reference":
            shutil.rmtree(mdir, ignore_errors=True)
    return res


@app.local_entrypoint()
def main(amr_only: bool = True):
    manifest = build_amr_gate_subset.remote(n_writers=20, eval_per_writer=20, ref_per_writer=10)
    amr_report, png = score_amr_gate_only.remote(manifest)
    out_dir = ROOT / "outputs" / "stage3_0"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "amr_sanity_grid_v2.png").write_bytes(png)
    (out_dir / "amr_sanity_gate_v2.json").write_text(json.dumps(amr_report, indent=2) + "\n")
    print("\n=== AMR v2 SANITY GATE ===")
    print(json.dumps(amr_report, indent=2))
