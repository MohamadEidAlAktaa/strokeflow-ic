"""Fast (~60s) follow-up resolving every Codex Stage 3.0 audit check on IAM-train + official word VAEs."""

from __future__ import annotations

import json
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-stage3-0-audit-fix")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

# Exact cached image from modal_stage3_0_live_bench.py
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


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=900)
def run_audit_checks() -> dict:
    import editdistance
    import numpy as np
    import torch
    from hwd.datasets import FolderDataset
    from hwd.scores import HWDScore
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    from handwriting.data.derender_filter import smooth_savgol_strokes
    from handwriting.eval.amr import estimate_amr_profile, render_amr
    from handwriting.schema import stroke_slices

    hwd_m = HWDScore(height=32)
    proc = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()

    def trocr_cer(pairs, bs=128):
        ed = ch = 0
        for i in range(0, len(pairs), bs):
            ck = pairs[i : i + bs]
            ims = [Image.open(p).convert("RGB") for p, _ in ck]
            px = proc(images=ims, return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
            with torch.no_grad():
                ids = trocr.generate(px, max_new_tokens=24, num_beams=1, use_cache=True)
            for (_, gt), pr in zip(ck, proc.batch_decode(ids, skip_special_tokens=True)):
                ed += editdistance.eval(pr.strip(), gt.strip())
                ch += max(1, len(gt.strip()))
        return round(ed / max(1, ch), 4)

    # 1. Paired word-level VAE round-trip HWD on iam_words (exact match to single-word eval!)
    word_vae = {}
    vbase = Path("/tmp/word_vae")
    if vbase.exists():
        shutil.rmtree(vbase)
    vbase.mkdir(parents=True)
    for m in ["reference", "vae_diffusionpen", "emuru_vae", "vae_sd3medium"]:
        try:
            z = vbase / f"iam_words__{m}.zip"
            urllib.request.urlretrieve(f"https://github.com/aimagelab/HWD/releases/download/generated/iam_words__{m}.zip", z)
            d = vbase / m
            with zipfile.ZipFile(z) as zf:
                zf.extractall(d)
            ch = [p for p in d.iterdir() if p.name != "__MACOSX"]
            if len(ch) == 1 and ch[0].is_dir():
                d = ch[0]
            if m == "reference":
                ref_ds = FolderDataset(str(d))
            else:
                word_vae[m] = round(float(hwd_m(FolderDataset(str(d)), ref_ds)), 4)
        except Exception as e:
            word_vae[m] = f"err:{e}"
    print("Paired iam_words VAE round-trip HWD:", word_vae, flush=True)

    # 2. Check AMR orig_xy AND deployable amr_tight (pad=0 vs pad=2) at nib_scale in {0.60, 0.72, 0.82, 0.92, 1.00}
    vol.reload()
    gm = json.loads((VOL / "data/iam/amr_gate/manifest.json").read_text())
    train_data = torch.load("/vol/data/iam/train_word_IAM.pt", map_location="cpu", weights_only=False)
    rows = [json.loads(line) for line in open("/vol/data/iam/amr_gate/strokes.jsonl")]
    profs = {int(w): estimate_amr_profile([train_data[i][0] for i in idxs], target_height=64) for w, idxs in gm["ref_map"].items()}

    cdir = Path("/tmp/amr_audit")
    if cdir.exists():
        shutil.rmtree(cdir)
    (cdir / "real").mkdir(parents=True)
    clean = []
    real_pairs = []
    for r in rows:
        npts = sum(len(s) for s in r["strokes"])
        if npts == 0 or (npts >= 480 and npts / max(1, len(r["text"])) > 50):
            continue
        rp = train_data[int(r["idx"])][0].convert("RGB")
        arr = np.asarray(rp)
        cols = np.flatnonzero(arr.mean(axis=2).min(axis=0) < 252)
        c0 = int(cols[0]) if len(cols) >= 4 else 0
        c1 = int(cols[-1]) + 1 if len(cols) >= 4 else rp.width
        rt = rp.crop((c0, 0, c1, rp.height))
        wd = cdir / "real" / f"w{int(r['writer_id']):04d}"
        wd.mkdir(exist_ok=True)
        p = wd / f"{r['id']}.png"
        rt.save(p)
        real_pairs.append((p, r["text"]))
        pts = np.vstack([np.hstack([np.asarray(s, np.float32), np.r_[np.zeros(len(s)-1), 1.0][:, None].astype(np.float32)]) for s in r["strokes"] if s])
        pts = smooth_savgol_strokes(pts, window=5, polyorder=2)
        clean.append((r, c0, rt.size, pts))
    real_ds = FolderDataset(str(cdir / "real"))
    real_cer = trocr_cer(real_pairs)

    amr_sweep = {"real_cer": real_cer, "n": len(clean)}
    for mode in ("tight_pad0", "tight_pad2", "orig_xy"):
        amr_sweep[mode] = {}
        for scale in (0.60, 0.72, 0.82, 1.00):
            sd = cdir / f"{mode}_{scale:.2f}"
            sd.mkdir()
            pairs = []
            for ri, (r, c0, (tw, th), pts_sm) in enumerate(clean):
                prof = profs[int(r["writer_id"])]
                ps = replace(prof, nib_width_px=max(1.0, prof.nib_width_px * scale), nib_rel_xheight=prof.nib_rel_xheight * scale)
                if mode.startswith("tight"):
                    pad = 0 if mode == "tight_pad0" else 2
                    yup = pts_sm.copy()
                    yup[:, 1] = -yup[:, 1]
                    im = Image.fromarray(render_amr(yup, ps, height=64, pad=pad, supersample=4, seed=ri))
                else:
                    ss = 4
                    canvas = Image.new("RGB", (tw * ss, th * ss), ps.bg_rgb)
                    draw = ImageDraw.Draw(canvas)
                    w0 = ps.nib_width_px
                    if ps.nib_rel_xheight > 0:
                        xh = float(np.percentile(pts_sm[:, 1], 85) - np.percentile(pts_sm[:, 1], 15))
                        if xh >= 6.0:
                            w0 = float(np.clip(ps.nib_rel_xheight * xh, 1.0, 12.0))
                    fill = tuple(int(v) for v in ps.ink_rgb)
                    for sl in stroke_slices(pts_sm[:, 2]):
                        seg = pts_sm[sl, :2]
                        coords = [(float((x - c0 + 0.5) * ss - 0.5), float((y + 0.5) * ss - 0.5)) for x, y in seg]
                        rad = max(0.0, w0 * ss - 1.0) / 2.0
                        for ci, (cx, cy) in enumerate(coords):
                            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=fill)
                            if ci:
                                draw.line([coords[ci - 1], (cx, cy)], fill=fill, width=max(1, round(w0 * ss)))
                    oa = np.asarray(canvas.resize((tw, th), Image.Resampling.LANCZOS), dtype=float)
                    sig = float(np.sqrt(max(0.0, ps.edge_psf_sigma**2 - 0.45**2)))
                    if sig > 0.05:
                        oa = ndi.gaussian_filter(oa, sigma=(sig, sig, 0))
                    oa += np.random.default_rng(ri).normal(0, ps.bg_std, oa.shape)
                    im = Image.fromarray(np.clip(oa, 0, 255).astype(np.uint8))
                wd = sd / f"w{int(r['writer_id']):04d}"
                wd.mkdir(exist_ok=True)
                p = wd / f"{r['id']}.png"
                im.save(p)
                pairs.append((p, r["text"]))
            amr_sweep[mode][f"{scale:.2f}"] = {"hwd": round(float(hwd_m(FolderDataset(str(sd)), real_ds)), 4), "cer": trocr_cer(pairs)}
    print("AMR audit sweep:", json.dumps(amr_sweep, indent=2), flush=True)

    # 3. Check DiffusionPen style encoder checkpoint key coverage + norm shrinkage across K
    sys.path.insert(0, "/opt/DiffusionPen")
    from feature_extractor import ImageEncoder
    from torchvision import transforms
    from handwriting.eval.amr import format_iam_canvas

    enc = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=False, trainable=False)
    raw_sd = torch.load("/vol/checkpoints/sota/diffusionpen/iam_style_diffusionpen.pth", map_location="cpu", weights_only=False)
    md = enc.state_dict()
    matched = [k for k, v in raw_sd.items() if k in md and md[k].shape == v.shape]
    missing = [k for k in md if k not in matched]
    extra = [k for k in raw_sd if k not in matched]
    md.update({k: raw_sd[k] for k in matched})
    enc.load_state_dict(md)
    enc.to("cuda").eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    bm = json.loads((VOL / "data/iam/bench30/manifest.json").read_text())
    jpegs = torch.load("/vol/data/iam/bench30/payload.pt", map_location="cpu", weights_only=False)
    all_r = [r["idx"] for r in bm["refs"]]
    feats = []
    with torch.no_grad():
        for i in range(0, len(all_r), 128):
            ck = [tf(format_iam_canvas(Image.open(BytesIO(jpegs[idx])).convert("RGB"))) for idx in all_r[i : i + 128]]
            feats.append(enc(torch.stack(ck).to("cuda")).float().cpu())
    fmap = {idx: f for idx, f in zip(all_r, torch.cat(feats))}
    norms_by_k = {}
    for k in (1, 5, 15, 25, 50):
        ns = []
        for w in bm["writers"]:
            ridxs = bm["writer_map"][str(w)]["refs"][:k]
            ns.append(float(torch.stack([fmap[i] for i in ridxs]).mean(0).norm()))
        norms_by_k[f"k{k}"] = round(float(np.mean(ns)), 3)

    # 4. Check bench30 TrOCR blank count + BRUSH vocab vs IAM-train vocab + calibration writer IDs overlap with Stage 3.1a val
    saved_htr = torch.load("/vol/checkpoints/eval/htr.pt", map_location="cpu", weights_only=True)
    brush_vocab = set(saved_htr["tokens"][2:])
    iam_chars = set("".join(str(x[1]) for x in train_data))
    oov_chars = sorted(iam_chars - brush_vocab)
    bench_oov_words = sum(1 for t in bm["targets"] if any(c not in brush_vocab for c in t["gt_text"]))
    # Check raw TrOCR blanks on bench30 refs
    blanks = 0
    for i in range(0, len(all_r), 128):
        ims = [Image.open(BytesIO(jpegs[idx])).convert("RGB") for idx in all_r[i : i + 128]]
        px = proc(images=ims, return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
        with torch.no_grad():
            ids = trocr.generate(px, max_new_tokens=24, num_beams=1, use_cache=True)
        blanks += sum(1 for s in proc.batch_decode(ids, skip_special_tokens=True) if not s.strip())

    # Check overlap between 20 AMR calibration writers and Stage 3.1a 39 val writers
    s31 = json.loads((VOL / "data/iam/stage3_1_iam/manifest.json").read_text()) if (VOL / "data/iam/stage3_1_iam/manifest.json").exists() else {}
    cal_w = set(gm["writers"])
    val_w = set(s31.get("val_writers", []))
    # Also check real GT CER by length on bench30 targets
    tgt_pairs = []
    tdir = Path("/tmp/bench_tgts")
    tdir.mkdir(exist_ok=True)
    for t in bm["targets"]:
        p = tdir / f"{t['idx']}.png"
        Image.open(BytesIO(jpegs[t["idx"]])).convert("RGB").save(p)
        tgt_pairs.append((p, t["gt_text"]))
    real_by_len = {
        "len_le_4": {"n": sum(1 for _, g in tgt_pairs if len(g) <= 4), "cer": trocr_cer([(p, g) for p, g in tgt_pairs if len(g) <= 4])},
        "len_5_to_8": {"n": sum(1 for _, g in tgt_pairs if 5 <= len(g) <= 8), "cer": trocr_cer([(p, g) for p, g in tgt_pairs if 5 <= len(g) <= 8])},
        "len_ge_9": {"n": sum(1 for _, g in tgt_pairs if len(g) >= 9), "cer": trocr_cer([(p, g) for p, g in tgt_pairs if len(g) >= 9])},
    }

    report = {
        "paired_word_vae_hwd": word_vae,
        "amr_sweep": amr_sweep,
        "dp_encoder_keys": {"matched": len(matched), "total_model": len(md), "missing_sample": missing[:10], "extra_sample": extra[:10]},
        "dp_mean_embedding_norm_by_k": norms_by_k,
        "bench30_trocr_blank_refs": blanks,
        "bench30_oov_target_words": bench_oov_words,
        "iam_train_oov_chars_vs_brush": oov_chars,
        "cal_writers_overlap_s31_val": sorted(cal_w & val_w),
        "bench30_real_cer_by_len": real_by_len,
    }
    print("\n=== AUDIT FIX REPORT ===")
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main():
    rep = run_audit_checks.remote()
    out = ROOT / "outputs" / "stage3_0" / "audit_fix_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print("Saved", out)
