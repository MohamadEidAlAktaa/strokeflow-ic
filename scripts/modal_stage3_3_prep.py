"""Stage 3.3 Prep: Build strictly untouched, line-disjoint fresh50 IAM-test benchmark (50 refs + 10 disjoint gallery + 10 disjoint targets),
derender refs using strict image-only TrOCR(ref) -> InkSight-Small-p (ZERO GT fallback), and cache official aimagelab/HWD iam_lines reference & SOTA zips."""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import time
import urllib.request
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-stage3-3-prep")
vol = modal.Volume.from_name("handwriting-research-vol")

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


def _tight_crop_horiz(pil_img, thresh: int = 250, margin: int = 1):
    import numpy as np
    rgb = pil_img.convert("RGB")
    cols = np.flatnonzero(np.asarray(rgb).mean(axis=2).min(axis=0) < thresh)
    return rgb if len(cols) < 2 else rgb.crop((max(0, int(cols[0]) - margin), 0, min(rgb.width, int(cols[-1]) + 1 + margin), rgb.height))


@app.function(image=torch_image, gpu="L40S", cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1200)
def build_fresh50_manifest(n_writers: int = 50, n_refs: int = 50, n_gallery: int = 10, n_targets: int = 10) -> dict:
    """Select n_writers untouched IAM-test writers (excluding bench30), partition lines disjointly, run TrOCR on refs (no GT fallback)."""
    import editdistance
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    vol.reload()
    fdir = VOL / "data" / "iam" / f"fresh{n_writers}"
    mpath = fdir / "manifest.json"
    ppath = fdir / "payload.pt"
    if mpath.exists() and ppath.exists():
        m = json.loads(mpath.read_text())
        print(f"Reusing cached fresh{n_writers} manifest: {m['stats']}", flush=True)
        return m["stats"]

    b30 = json.loads((VOL / "data/iam/bench30/manifest.json").read_text())
    retired = set(b30["writers"] if isinstance(b30, dict) and "writers" in b30 else [r["writer_id"] for r in b30])
    td = torch.load("/vol/data/iam/test_word_IAM.pt", map_location="cpu", weights_only=False)
    by_wl = defaultdict(lambda: defaultdict(list))
    for i, (im, txt, wid, path) in enumerate(td):
        t = str(txt).strip()
        if not t or (not any(c.isalnum() for c in t) and len(t) == 1) or len(t) > 24:
            continue
        stem = Path(str(path)).stem
        parts = stem.split("-")
        lid = "-".join(parts[:3]) if len(parts) >= 3 else stem
        wpos = int(parts[3]) if len(parts) >= 4 and parts[3].isdigit() else 0
        form = "-".join(parts[:2]) if len(parts) >= 2 else stem
        by_wl[int(wid)][lid].append((wpos, i, t, stem, form))

    # Verify zero form overlap with Stage 3.1a IAM-train manifest
    s31_m = json.loads((VOL / "data/iam/stage3_1_iam/manifest.json").read_text())
    train_forms = {"-".join(it["stem"].split("-")[:2]) for it in s31_m["items"]}

    rng = random.Random(2026)
    candidates = []
    for w in sorted(by_wl):
        if w in retired:
            continue
        lines = [(lid, sorted(ws, key=lambda x: x[0])) for lid, ws in sorted(by_wl[w].items())]
        if sum(len(ws) for _, ws in lines) < n_refs + n_gallery + n_targets:
            continue
        # Partition lines strictly disjointly into target, gallery, and ref lines with minimal overshoot
        rng.shuffle(lines)
        rem = list(lines)

        def take_lines(need):
            picked, picked_ids = [], set()
            while len(picked) < need and rem:
                gap = need - len(picked)
                # Prefer a line whose length is <= gap (largest first), else smallest line that finishes it
                under = [k for k, (_, ws) in enumerate(rem) if len(ws) <= gap]
                if under:
                    bi = max(under, key=lambda k: len(rem[k][1]))
                else:
                    bi = min(range(len(rem)), key=lambda k: len(rem[k][1]))
                lid, ws = rem.pop(bi)
                picked.extend((lid, *x) for x in ws)
                picked_ids.add(lid)
            return picked, picked_ids

        tgt_ws, tgt_lines = take_lines(n_targets)
        gal_ws, gal_lines = take_lines(n_gallery)
        ref_ws = [(lid, *x) for lid, ws in rem for x in ws]
        ref_lines = {lid for lid, _ in rem}
        # Need at least n_targets, n_gallery, n_refs
        if len(tgt_ws) >= n_targets and len(gal_ws) >= n_gallery and len(ref_ws) >= n_refs:
            assert tgt_lines.isdisjoint(gal_lines) and tgt_lines.isdisjoint(ref_lines) and gal_lines.isdisjoint(ref_lines)
            # Prefer len>=2 words for targets (matching standard word eval) while keeping deterministic shuffle
            rng.shuffle(tgt_ws)
            rng.shuffle(gal_ws)
            rng.shuffle(ref_ws)
            candidates.append((w, ref_ws[:n_refs], gal_ws[:n_gallery], tgt_ws[:n_targets], sorted(ref_lines), sorted(gal_lines), sorted(tgt_lines)))

    print(f"Found {len(candidates)} fresh untouched IAM-test writers with line-disjoint {n_refs}/{n_gallery}/{n_targets}", flush=True)
    if len(candidates) < n_writers:
        print(f"Adjusting n_writers {n_writers} -> {len(candidates)} (max available with disjoint lines)", flush=True)
        n_writers = len(candidates)
    chosen = sorted(rng.sample(candidates, n_writers), key=lambda x: x[0])

    # Run batched fp16 TrOCR on ALL ref images (and real target images for reference CER)
    proc = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()

    def trocr_batch(imgs, bs=128):
        out = []
        for i in range(0, len(imgs), bs):
            px = proc(images=[im.convert("RGB") for im in imgs[i : i + bs]], return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
            with torch.no_grad():
                ids = trocr.generate(px, max_new_tokens=24, num_beams=1, use_cache=True)
            out.extend([p.strip() for p in proc.batch_decode(ids, skip_special_tokens=True)])
        return out

    jpegs: dict[int, bytes] = {}
    refs, gallery, targets = [], [], []
    writer_map = {}
    all_forms = set()
    ref_ims_for_ocr = []
    for w, rws, gws, tws, rls, gls, tls in chosen:
        writer_map[str(w)] = {
            "refs": [x[2] for x in rws],
            "gallery": [x[2] for x in gws],
            "targets": [x[2] for x in tws],
            "ref_lines": rls,
            "gallery_lines": gls,
            "target_lines": tls,
        }
        for role, lst, dest in [("ref", rws, refs), ("gallery", gws, gallery), ("target", tws, targets)]:
            for lid, wpos, idx, txt, stem, form in lst:
                all_forms.add(form)
                im = _tight_crop_horiz(td[idx][0])
                if idx not in jpegs:
                    buf = BytesIO()
                    im.save(buf, format="JPEG", quality=95)
                    jpegs[idx] = buf.getvalue()
                dest.append({"idx": idx, "writer_id": w, "role": role, "line_id": lid, "word_pos": wpos, "stem": stem, "gt_text": txt})
                if role == "ref":
                    ref_ims_for_ocr.append(im)

    assert all_forms.isdisjoint(train_forms), f"LEAKAGE with IAM-train forms: {all_forms & train_forms}"
    ref_preds = trocr_batch(ref_ims_for_ocr)
    blanks = 0
    ed_r = ch_r = 0
    for rec, pred in zip(refs, ref_preds):
        # STRICT image-only parity: NEVER fall back to gt_text!
        clean = pred.strip().strip(" .,;:'\"")
        rec["trocr_raw"] = pred
        rec["trocr_text"] = clean
        if not clean:
            blanks += 1
        ed_r += editdistance.eval(clean, rec["gt_text"])
        ch_r += max(1, len(rec["gt_text"]))

    from PIL import Image
    tgt_preds = trocr_batch([Image.open(BytesIO(jpegs[t["idx"]])) for t in targets])
    ed_t = ch_t = 0
    for t, p in zip(targets, tgt_preds):
        ed_t += editdistance.eval(p.strip(), t["gt_text"].strip())
        ch_t += max(1, len(t["gt_text"].strip()))

    writers = [x[0] for x in chosen]
    stats = {
        "n_writers": n_writers,
        "n_refs": len(refs),
        "n_gallery": len(gallery),
        "n_targets": len(targets),
        "ref_trocr_blanks": blanks,
        "ref_trocr_cer_stripped": round(ed_r / max(1, ch_r), 4),
        "real_target_trocr_cer": round(ed_t / max(1, ch_t), 4),
        "n_unique_forms": len(all_forms),
        "overlap_bench30": len(set(writers) & retired),
        "overlap_iam_train_forms": len(all_forms & train_forms),
        "manifest_hash": hashlib.sha256(json.dumps(writers).encode()).hexdigest(),
    }
    fdir.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps({"writers": writers, "writer_map": writer_map, "refs": refs, "gallery": gallery, "targets": targets, "stats": stats}, indent=2))
    torch.save(jpegs, ppath)
    vol.commit()
    print(f"Saved fresh{n_writers} manifest & payload ({ppath.stat().st_size/1e6:.1f} MB): {stats}", flush=True)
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


@app.function(image=inksight_image, gpu="L40S", volumes={"/vol": vol}, timeout=1800, max_containers=4)
def derender_fresh50_shard(shard_idx: int, n_shards: int = 4, n_writers: int = 50, batch_size: int = 16) -> dict:
    """Derender fresh50 refs (using STRICT image-only TrOCR text, blank -> 'Derender the ink.') + gallery/targets (for diagnostic AMR ceiling)."""
    import tensorflow as tf
    import tensorflow_text  # noqa: F401
    from PIL import Image

    vol.reload()
    fdir = VOL / "data" / "iam" / f"fresh{n_writers}"
    sdir = fdir / "strokes"
    sdir.mkdir(parents=True, exist_ok=True)
    out_path = sdir / f"shard_{shard_idx:02d}_of_{n_shards:02d}.jsonl"
    manifest = json.loads((fdir / "manifest.json").read_text())
    # Use a lightweight zip export of payload.pt created in export_fresh50_zip (since TF image has no torch)
    zpath = fdir / "words_jpegs.zip"
    all_items = manifest["refs"] + manifest["gallery"] + manifest["targets"]
    shard = [it for i, it in enumerate(all_items) if i % n_shards == shard_idx]
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["idx"])
    todo = [it for it in shard if it["idx"] not in done]
    if not todo:
        return {"shard": shard_idx, "n": len(shard), "resumed": len(done), "done_now": 0}

    local_dir = Path("/tmp/f50_jpgs")
    if local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as zf:
        for it in todo:
            nm = f"{it['idx']}.jpg"
            (local_dir / nm).write_bytes(zf.read(nm))

    model = tf.saved_model.load("/vol/checkpoints/sota/inksight_small_p")
    cf = model.signatures["serving_default"]

    def run_b(jpegs, prompts):
        out = cf(input_text=tf.constant(prompts, dtype=tf.string), **{"image/encoded": tf.reshape(tf.constant(jpegs, dtype=tf.string), (-1, 1))})
        raw = out["output_0"].numpy()
        return [raw[i][0].decode("utf-8", errors="replace") for i in range(len(prompts))]

    t0 = time.perf_counter()
    written = fb = empty = 0
    buf = []
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        rl = len(chunk)
        if rl < batch_size:
            chunk = chunk + [chunk[-1]] * (batch_size - rl)
        jpgs, metas, prompts = [], [], []
        for it in chunk:
            im = Image.open(local_dir / f"{it['idx']}.jpg")
            pim, meta = _tight_crop_and_pad_224(im)
            b = BytesIO(); pim.save(b, format="JPEG", quality=95)
            jpgs.append(b.getvalue()); metas.append(meta)
            # STRICT: refs NEVER see gt_text!
            if it["role"] == "ref":
                ptxt = it.get("trocr_text", "").strip()
                prompts.append(f"Derender the ink: {ptxt}" if ptxt else "Derender the ink.")
            else:
                prompts.append(f"Derender the ink: {it['gt_text']}")
        outs = run_b(jpgs, prompts)
        for it, meta, raw_txt, jpg in zip(chunk[:rl], metas[:rl], outs[:rl], jpgs[:rl]):
            strokes = _detok(raw_txt, meta)
            used_fb = False
            if not strokes:
                strokes = _detok(run_b([jpg] * batch_size, ["Derender the ink."] * batch_size)[0], meta)
                if strokes:
                    fb += 1; used_fb = True
                else:
                    empty += 1
            buf.append(json.dumps({"idx": it["idx"], "writer_id": it["writer_id"], "role": it["role"], "strokes": strokes, "fallback": used_fb}))
        written += rl
        if len(buf) >= 256 or start + batch_size >= len(todo):
            with out_path.open("a") as f:
                f.write("\n".join(buf) + "\n")
            buf.clear(); vol.commit()
    return {"shard": shard_idx, "n": len(shard), "resumed": len(done), "done_now": written, "fb": fb, "empty": empty, "elapsed_s": round(time.perf_counter() - t0, 1)}


@app.function(image=torch_image, cpu=2, memory=8192, volumes={"/vol": vol}, timeout=900)
def export_zip_and_cache_hwd_lines(n_writers: int = 50) -> dict:
    """Export fresh50 payload.pt -> words_jpegs.zip and cache official aimagelab/HWD iam_lines release zips."""
    import torch
    vol.reload()
    fdir = VOL / "data" / "iam" / f"fresh{n_writers}"
    zpath = fdir / "words_jpegs.zip"
    if not zpath.exists():
        jpegs = torch.load(fdir / "payload.pt", map_location="cpu", weights_only=False)
        tmp = Path("/tmp/f50.zip")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            for k, v in jpegs.items():
                zf.writestr(f"{k}.jpg", v)
        shutil.copy2(tmp, zpath)
    ldir = VOL / "data" / "iam" / "hwd_iam_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    cached = {}
    for m in ["reference", "emuru", "diffusionpen", "vatrpp", "onedm"]:
        dst = ldir / f"iam_lines__{m}.zip"
        if not dst.exists():
            tmp = Path(f"/tmp/iam_lines__{m}.zip")
            url = f"https://github.com/aimagelab/HWD/releases/download/generated/iam_lines__{m}.zip"
            urllib.request.urlretrieve(url, tmp)
            shutil.copy2(tmp, dst)
        with zipfile.ZipFile(dst) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        cached[m] = {"mb": round(dst.stat().st_size / 1e6, 1), "n_files": len(names), "sample": names[:5]}
    vol.commit()
    return cached


@app.local_entrypoint()
def main(n_writers: int = 50, n_shards: int = 4):
    stats = build_fresh50_manifest.remote(n_writers=n_writers)
    print("fresh50 manifest:", json.dumps(stats, indent=2), flush=True)
    cached_lines = export_zip_and_cache_hwd_lines.remote(n_writers=n_writers)
    print("Cached HWD iam_lines:", json.dumps(cached_lines, indent=2), flush=True)
    futs = [derender_fresh50_shard.spawn(i, n_shards, n_writers) for i in range(n_shards)]
    res = [f.get() for f in futs]
    out = ROOT / "outputs" / "stage3_3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fresh50_prep_summary.json").write_text(json.dumps({"stats": stats, "hwd_lines": cached_lines, "shards": res}, indent=2) + "\n")
    print("Stage 3.3 prep COMPLETE:", json.dumps(res, indent=2))
