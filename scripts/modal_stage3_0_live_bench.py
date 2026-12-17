"""Stage 3.0 live K in {1,5,15,25,50} IAM Test benchmark: DiffusionPen vs. Emuru vs. StrokeFlow-IC v2."""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")
KS = [1, 5, 15, 25, 50]

app = modal.App("handwriting-stage3-0-live-bench")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

# Exact cached image layers from modal_stage3_0_gates.py (zero rebuild!)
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
    from PIL import Image

    if pil_img.width < 1 or pil_img.height < 1:
        return Image.new("RGB", (32, 64), (255, 255, 255))
    rgb = pil_img.convert("RGB")
    gray = np.asarray(rgb).mean(axis=2)
    cols = np.flatnonzero(gray.min(axis=0) < thresh)
    if len(cols) < 2:
        return rgb if rgb.width >= 4 else Image.new("RGB", (32, max(4, rgb.height)), (255, 255, 255))
    c0 = max(0, int(cols[0]) - margin)
    c1 = min(rgb.width, int(cols[-1]) + 1 + margin)
    return rgb.crop((c0, 0, c1, rgb.height))


def _load_trocr():
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    proc = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    mdl = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()
    return proc, mdl


def _trocr_predict(pil_images, proc, mdl, batch_size: int = 64, max_new_tokens: int = 24) -> list[str]:
    import torch

    preds = []
    for i in range(0, len(pil_images), batch_size):
        chunk = [im.convert("RGB") for im in pil_images[i : i + batch_size]]
        px = proc(images=chunk, return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
        with torch.no_grad():
            ids = mdl.generate(px, max_new_tokens=max_new_tokens, num_beams=1, use_cache=True)
        preds.extend(s.strip() for s in proc.batch_decode(ids, skip_special_tokens=True))
    return preds


def _load_dp_style_encoder():
    import torch

    sys.path.insert(0, "/opt/DiffusionPen")
    from feature_extractor import ImageEncoder

    enc = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=False, trainable=False)
    sd = torch.load("/vol/checkpoints/sota/diffusionpen/iam_style_diffusionpen.pth", map_location="cpu", weights_only=False)
    md = enc.state_dict()
    sd = {k: v for k, v in sd.items() if k in md and md[k].shape == v.shape}
    md.update(sd)
    enc.load_state_dict(md)
    return enc.to("cuda").eval()


def _extract_dp_features(pil_images, enc, batch_size: int = 128):
    import torch
    from torchvision import transforms
    from handwriting.eval.amr import format_iam_canvas

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    feats = []
    with torch.no_grad():
        for i in range(0, len(pil_images), batch_size):
            batch = torch.stack([tf(format_iam_canvas(im, height=64, max_width=256)) for im in pil_images[i : i + batch_size]]).to("cuda")
            feats.append(enc(batch).float().cpu())
    return torch.cat(feats, dim=0)


def _score_generation_set(
    gen_records: list[tuple[int, str, str, object]],  # (wid, sample_id, gt_text, PIL.Image tight)
    real_target_dir: Path,
    real_ref_centroids,  # dict[int, Tensor(D)] normalized
    writer_order: list[int],
    hwd_m,
    trocr_proc,
    trocr_mdl,
    style_enc,
    work_dir: Path,
) -> tuple[dict, list[tuple[str, str, int, int]]]:
    import editdistance
    import torch
    import torch.nn.functional as F
    from hwd.datasets import FolderDataset

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    imgs, gts, wids = [], [], []
    for wid, sid, gt, im in gen_records:
        wdir = work_dir / f"w{wid:04d}"
        wdir.mkdir(exist_ok=True)
        im.convert("RGB").save(wdir / f"{sid}.png")
        imgs.append(im)
        gts.append(gt)
        wids.append(wid)

    hwd_val = float(hwd_m(FolderDataset(str(work_dir)), FolderDataset(str(real_target_dir))))
    preds = _trocr_predict(imgs, trocr_proc, trocr_mdl, batch_size=64, max_new_tokens=24)
    edits_total = chars_total = 0
    per_item = []
    for gt, pr in zip(gts, preds):
        e = editdistance.eval(pr, gt)
        c = max(1, len(gt))
        edits_total += e
        chars_total += c
        per_item.append((gt, pr, e, c))
    cer = edits_total / max(1, chars_total)

    feats = F.normalize(_extract_dp_features(imgs, style_enc), dim=-1)
    cent_mat = torch.stack([real_ref_centroids[w] for w in writer_order], dim=0)  # (W, D)
    w_to_pos = {w: i for i, w in enumerate(writer_order)}
    sims = feats @ cent_mat.T  # (N, W)
    top1 = top5 = 0
    cos_sum = 0.0
    for i, w in enumerate(wids):
        idx = w_to_pos[w]
        cos_sum += float(sims[i, idx])
        order = torch.argsort(sims[i], descending=True)
        if int(order[0]) == idx:
            top1 += 1
        if idx in order[:5].tolist():
            top5 += 1
    n = max(1, len(wids))
    return (
        {
            "n": len(wids),
            "hwd": round(hwd_val, 4),
            "cer_trocr": round(cer, 4),
            "writer_top1": round(top1 / n, 4),
            "writer_top5": round(top5 / n, 4),
            "writer_cos": round(cos_sum / n, 4),
        },
        per_item,
    )


def _pil_to_jpeg(im) -> bytes:
    buf = BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=900)
def prepare_iam_bench(n_writers: int = 30, targets_per_writer: int = 10) -> dict:
    """Build frozen nested K in {1,5,15,25,50} IAM Test manifest + TrOCR ref transcripts (image-only parity)."""
    import editdistance
    import torch

    out_dir = VOL / "data" / "iam" / f"bench{n_writers}"
    mpath = out_dir / "manifest.json"
    ppath = out_dir / "payload.pt"
    if mpath.exists() and ppath.exists():
        print(f"Reusing cached {mpath}", flush=True)
        return json.loads(mpath.read_text())

    data = torch.load("/vol/data/iam/test_word_IAM.pt", map_location="cpu", weights_only=False)
    by_w = defaultdict(list)
    for idx, (img, text, wid, path) in enumerate(data):
        t = str(text).strip()
        if len(t) >= 2 and any(c.isalnum() for c in t):
            by_w[int(wid)].append((idx, t))
    eligible = sorted([w for w, items in by_w.items() if len(items) >= 50 + targets_per_writer])
    rng = random.Random(2026)
    chosen = sorted(rng.sample(eligible, n_writers))

    ref_records, target_records = [], []
    ref_imgs_for_ocr, ref_gts = [], []
    writer_map = {}
    jpegs = {}
    for wid in chosen:
        pool = list(by_w[wid])
        rng.shuffle(pool)
        targets = pool[:targets_per_writer]
        refs = pool[targets_per_writer : targets_per_writer + 50]
        writer_map[str(wid)] = {"refs": [i for i, _ in refs], "targets": [i for i, _ in targets]}
        for idx, t in refs:
            im = _tight_crop_horiz(data[idx][0])
            jpegs[idx] = _pil_to_jpeg(im)
            ref_records.append({"idx": idx, "writer_id": wid, "gt_text": t})
            ref_imgs_for_ocr.append(im)
            ref_gts.append(t)
        for idx, t in targets:
            im = _tight_crop_horiz(data[idx][0])
            jpegs[idx] = _pil_to_jpeg(im)
            target_records.append({"idx": idx, "writer_id": wid, "gt_text": t})

    proc, mdl = _load_trocr()
    print(f"Running TrOCR on {len(ref_records)} ref words + {len(target_records)} target words...", flush=True)
    ref_preds = _trocr_predict(ref_imgs_for_ocr, proc, mdl, batch_size=64, max_new_tokens=24)
    re_ed = sum(editdistance.eval(p, g) for p, g in zip(ref_preds, ref_gts))
    re_ch = sum(max(1, len(g)) for g in ref_gts)
    for rec, pred in zip(ref_records, ref_preds):
        rec["trocr_blank"] = not bool(pred.strip())
        rec["trocr_text"] = pred.strip()

    from PIL import Image
    tgt_imgs = [Image.open(BytesIO(jpegs[r["idx"]])) for r in target_records]
    tgt_preds = _trocr_predict(tgt_imgs, proc, mdl, batch_size=64, max_new_tokens=24)
    te_ed = sum(editdistance.eval(p, r["gt_text"]) for p, r in zip(tgt_preds, target_records))
    te_ch = sum(max(1, len(r["gt_text"])) for r in target_records)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(jpegs, ppath)
    manifest = {
        "n_writers": n_writers,
        "targets_per_writer": targets_per_writer,
        "ks": KS,
        "writers": chosen,
        "writer_map": writer_map,
        "refs": ref_records,
        "targets": target_records,
        "ref_trocr_cer": round(re_ed / max(1, re_ch), 4),
        "real_target_trocr_cer": round(te_ed / max(1, te_ch), 4),
    }
    mpath.write_text(json.dumps(manifest, indent=2))
    vol.commit()
    print(f"Saved bench{n_writers}: ref_trocr_cer={manifest['ref_trocr_cer']}, real_target_cer={manifest['real_target_trocr_cer']}", flush=True)
    return manifest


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


@app.function(image=inksight_image, gpu="L40S", volumes={"/vol": vol}, timeout=1800)
def derender_bench_shard(shard_idx: int, n_shards: int, n_writers: int = 30, batch_size: int = 16) -> dict:
    """Derender one shard of IAM test ref words using TrOCR predicted transcripts (image-only parity)."""
    import tensorflow as tf
    import tensorflow_text  # noqa: F401
    from PIL import Image

    # Avoid loading torch inside TF container; use pre-exported JSON/JPEG list passed via volume pickle/npz
    bdir = VOL / "data" / "iam" / f"bench{n_writers}"
    out_path = bdir / f"ref_strokes_s{shard_idx:02d}.jsonl"
    vol.reload()
    items = json.loads((bdir / "refs_for_tf.json").read_text())
    shard = [it for i, it in enumerate(items) if i % n_shards == shard_idx]
    if out_path.exists() and sum(1 for _ in out_path.open()) == len(shard):
        return {"shard": shard_idx, "cached": True, "n": len(shard)}

    # Sort shard by text length for faster batching
    shard.sort(key=lambda x: len(x["trocr_text"]))
    # Extract zip of ref jpegs to /tmp SSD
    local_dir = Path("/tmp/bench_refs")
    if local_dir.exists():
        shutil.rmtree(local_dir)
    with zipfile.ZipFile(bdir / "refs_jpegs.zip") as zf:
        zf.extractall(local_dir)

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
    results = []
    for start in range(0, len(shard), batch_size):
        chunk = shard[start : start + batch_size]
        real_len = len(chunk)
        if real_len < batch_size:
            chunk = chunk + [chunk[-1]] * (batch_size - real_len)
        jpgs, metas, prompts = [], [], []
        for it in chunk:
            im = Image.open(local_dir / f"{it['idx']}.jpg")
            pad_im, meta = _tight_crop_and_pad_224(im)
            jpgs.append(_pil_to_jpeg(pad_im))
            metas.append(meta)
            prompts.append(f"Derender the ink: {it['trocr_text']}")
        outs = run_b(jpgs, prompts)
        for it, meta, raw_txt, jpg in zip(chunk[:real_len], metas[:real_len], outs[:real_len], jpgs[:real_len]):
            strokes = _detok(raw_txt, meta)
            if not strokes:
                strokes = _detok(run_b([jpg] * batch_size, ["Derender the ink."] * batch_size)[0], meta)
            results.append({"idx": it["idx"], "writer_id": it["writer_id"], "trocr_text": it["trocr_text"], "strokes": strokes})
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    dt = time.perf_counter() - t0
    print(f"Shard {shard_idx}: {len(results)} words in {dt:.1f}s ({len(results)/max(dt,1e-6):.2f} w/s)", flush=True)
    return {"shard": shard_idx, "n": len(results), "elapsed_s": round(dt, 1)}


@app.function(image=torch_image, cpu=4, memory=8192, volumes={"/vol": vol}, timeout=300)
def export_refs_for_tf(n_writers: int = 30) -> int:
    import torch

    bdir = VOL / "data" / "iam" / f"bench{n_writers}"
    vol.reload()
    zpath = bdir / "refs_jpegs.zip"
    jpath = bdir / "refs_for_tf.json"
    manifest = json.loads((bdir / "manifest.json").read_text())
    if zpath.exists() and jpath.exists():
        return len(manifest["refs"])
    jpegs = torch.load(bdir / "payload.pt", map_location="cpu", weights_only=False)
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for r in manifest["refs"]:
            zf.writestr(f"{r['idx']}.jpg", jpegs[r["idx"]])
    jpath.write_text(json.dumps(manifest["refs"]))
    vol.commit()
    return len(manifest["refs"])


def _setup_real_eval_dirs(manifest, jpegs, style_enc):
    import torch.nn.functional as F
    from PIL import Image

    real_tgt_dir = Path("/tmp/real_targets")
    if real_tgt_dir.exists():
        shutil.rmtree(real_tgt_dir)
    real_tgt_dir.mkdir(parents=True)
    for r in manifest["targets"]:
        wdir = real_tgt_dir / f"w{r['writer_id']:04d}"
        wdir.mkdir(exist_ok=True)
        Image.open(BytesIO(jpegs[r["idx"]])).convert("RGB").save(wdir / f"t_{r['idx']}.png")

    # Compute normalized real writer centroids from all 50 real ref words per writer
    centroids = {}
    for w in manifest["writers"]:
        ridxs = manifest["writer_map"][str(w)]["refs"]
        rims = [Image.open(BytesIO(jpegs[i])).convert("RGB") for i in ridxs]
        feats = F.normalize(_extract_dp_features(rims, style_enc), dim=-1)
        centroids[w] = F.normalize(feats.mean(dim=0), dim=-1)
    return real_tgt_dir, centroids


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=1800)
def eval_diffusionpen_kshot(n_writers: int = 30) -> tuple[dict, bytes]:
    """Run official DiffusionPen (ECCV 2024) at K in {1,5,15,25,50} by averaging K MobileNetV2 style features."""
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler
    from hwd.scores import HWDScore
    from PIL import Image
    from transformers import CanineModel, CanineTokenizer

    sys.path.insert(0, "/opt/DiffusionPen")
    from unet import UNetModel

    vol.reload()
    bdir = VOL / "data" / "iam" / f"bench{n_writers}"
    manifest = json.loads((bdir / "manifest.json").read_text())
    jpegs = torch.load(bdir / "payload.pt", map_location="cpu", weights_only=False)

    style_enc = _load_dp_style_encoder()
    real_tgt_dir, centroids = _setup_real_eval_dirs(manifest, jpegs, style_enc)
    # Precompute raw (unnormalized) DP MobileNetV2 style embeddings for every ref word!
    all_ref_idxs = [r["idx"] for r in manifest["refs"]]
    all_ref_imgs = [Image.open(BytesIO(jpegs[i])).convert("RGB") for i in all_ref_idxs]
    all_ref_feats = _extract_dp_features(all_ref_imgs, style_enc)
    ref_feat_map = {idx: all_ref_feats[i] for i, idx in enumerate(all_ref_idxs)}

    # Load DiffusionPen UNet + CANINE + SD-1.5 VAE + DDIM
    tokenizer = CanineTokenizer.from_pretrained("google/canine-c")
    text_encoder = CanineModel.from_pretrained("google/canine-c").to("cuda").eval()
    text_encoder = torch.nn.DataParallel(text_encoder, device_ids=[0])
    args = SimpleNamespace(
        device="cuda",
        model_name="diffusionpen",
        img_feat=True,
        interpolation=False,
        latent=True,
        color=True,
        img_size=(64, 256),
        mix_rate=None,
        unet="unet_latent",
    )
    unet = UNetModel(
        image_size=(64, 256),
        in_channels=4,
        model_channels=320,
        out_channels=4,
        num_res_blocks=1,
        attention_resolutions=(1, 1),
        channel_mult=(1, 1),
        num_heads=4,
        num_classes=339,
        context_dim=320,
        vocab_size=79,
        text_encoder=text_encoder,
        args=args,
    )
    unet = torch.nn.DataParallel(unet, device_ids=[0]).to("cuda").eval()
    sd = torch.load("/vol/checkpoints/sota/diffusionpen/ema_ckpt.pt", map_location="cpu", weights_only=False)
    unet.load_state_dict(sd, strict=True)
    vae = AutoencoderKL.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="vae").to("cuda").eval()
    ddim = DDIMScheduler.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="scheduler")
    ddim.set_timesteps(50)

    hwd_m = HWDScore(height=32)
    t_proc, t_mdl = _load_trocr()
    # Score real GT targets against real 50-ref centroids for exact 30-writer oracle ceiling
    real_recs = [(t["writer_id"], f"t_{t['idx']}", t["gt_text"], Image.open(BytesIO(jpegs[t["idx"]])).convert("RGB")) for t in manifest["targets"]]
    real_oracle, _ = _score_generation_set(real_recs, real_tgt_dir, centroids, manifest["writers"], hwd_m, t_proc, t_mdl, style_enc, Path("/tmp/real_oracle"))
    print(f"Real GT 30-writer oracle: {real_oracle}", flush=True)
    results = {"real_oracle": real_oracle}
    saved_samples = {}
    targets = manifest["targets"]
    bs = 32
    for k in KS:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        gen_records = []
        for start in range(0, len(targets), bs):
            chunk = targets[start : start + bs]
            n = len(chunk)
            texts = [c["gt_text"] for c in chunk]
            tok = tokenizer(texts, padding="max_length", truncation=True, return_tensors="pt", max_length=40).to("cuda")
            s_feats = []
            for c in chunk:
                ridxs = manifest["writer_map"][str(c["writer_id"])]["refs"][:k]
                mean_f = torch.stack([ref_feat_map[i] for i in ridxs], dim=0).mean(dim=0)
                s_feats.append(mean_f.unsqueeze(0).expand(5, -1))
            style_batch = torch.cat(s_feats, dim=0).to("cuda")  # (n*5, D)
            labels = torch.zeros(n, dtype=torch.long, device="cuda")
            x = torch.randn((n, 4, 8, 32), device="cuda")
            with torch.no_grad():
                for step_t in ddim.timesteps:
                    tt = torch.full((n,), int(step_t.item()), dtype=torch.long, device="cuda")
                    with torch.autocast("cuda", dtype=torch.float16):
                        eps = unet(x, tt, tok, labels, original_images=None, mix_rate=None, style_extractor=style_batch)
                    x = ddim.step(eps.float(), step_t, x).prev_sample
                dec = vae.decode(x / 0.18215).sample
            dec = ((dec / 2 + 0.5).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            for c, arr in zip(chunk, dec):
                im = _tight_crop_horiz(Image.fromarray(arr))
                gen_records.append((c["writer_id"], f"t_{c['idx']}", c["gt_text"], im))
                if k in (1, 5, 50) and len(saved_samples.get(k, [])) < 10:
                    saved_samples.setdefault(k, []).append((c["gt_text"], c["idx"], im))
        scores, _ = _score_generation_set(
            gen_records, real_tgt_dir, centroids, manifest["writers"], hwd_m, t_proc, t_mdl, style_enc, Path(f"/tmp/dp_k{k}")
        )
        scores["delta_cer"] = round(scores["cer_trocr"] - manifest["real_target_trocr_cer"], 4)
        scores["elapsed_s"] = round(time.perf_counter() - t0, 1)
        results[f"k{k}"] = scores
        print(f"DiffusionPen K={k:2d}: {scores}", flush=True)

    # Save visual preview strip (Real | K=1 | K=5 | K=50)
    n_vis = min(8, len(saved_samples[5]))
    fig, axes = plt.subplots(n_vis, 4, figsize=(11, 1.15 * n_vis))
    for i in range(n_vis):
        gt, idx, im5 = saved_samples[5][i]
        real_im = Image.open(BytesIO(jpegs[idx])).convert("RGB")
        im1 = saved_samples[1][i][2]
        im50 = saved_samples[50][i][2]
        for j, (im, title) in enumerate([(real_im, f"Real: {gt!r}"), (im1, "DP K=1"), (im5, "DP K=5"), (im50, "DP K=50")]):
            axes[i, j].imshow(im)
            axes[i, j].set_title(title, fontsize=8)
            axes[i, j].axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return results, buf.getvalue()


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=1800)
def eval_emuru_kshot(n_writers: int = 30) -> tuple[dict, bytes]:
    """Run official Emuru (CVPR 2025) at K in {1,5,15,25,50} by concatenating style words up to width budget."""
    import matplotlib.pyplot as plt
    import torch
    from hwd.scores import HWDScore
    from PIL import Image
    from torchvision.transforms import functional as TF
    from transformers import AutoModel

    vol.reload()
    bdir = VOL / "data" / "iam" / f"bench{n_writers}"
    manifest = json.loads((bdir / "manifest.json").read_text())
    jpegs = torch.load(bdir / "payload.pt", map_location="cpu", weights_only=False)
    ref_lookup = {r["idx"]: r for r in manifest["refs"]}

    style_enc = _load_dp_style_encoder()
    real_tgt_dir, centroids = _setup_real_eval_dirs(manifest, jpegs, style_enc)
    emuru = AutoModel.from_pretrained("blowing-up-groundhogs/emuru", trust_remote_code=True).to("cuda").eval()
    hwd_m = HWDScore(height=32)
    t_proc, t_mdl = _load_trocr()

    def build_style_strip(ridxs: list[int], max_w: int = 1024):
        crops, txts = [], []
        cur_w = 0
        gap = 18
        for i in ridxs:
            im = Image.open(BytesIO(jpegs[i])).convert("RGB")
            im = im.resize((max(1, im.width * 64 // im.height), 64), Image.Resampling.LANCZOS)
            add_w = im.width + (gap if crops else 0)
            if crops and cur_w + add_w > max_w:
                break
            crops.append(im)
            txts.append(ref_lookup[i]["trocr_text"])
            cur_w += add_w
        strip = Image.new("RGB", (max(8, cur_w), 64), (255, 255, 255))
        x = 0
        for im in crops:
            strip.paste(im, (x, 0))
            x += im.width + gap
        t = TF.normalize(TF.to_tensor(strip), [0.5], [0.5]).to("cuda")
        return t, " ".join(txts), len(crops)

    results = {}
    saved_samples = {}
    targets = manifest["targets"]
    for k in KS:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        gen_records = []
        used_counts = []
        style_cache = {}
        for c in targets:
            w = c["writer_id"]
            if w not in style_cache:
                style_cache[w] = build_style_strip(manifest["writer_map"][str(w)]["refs"][:k], max_w=1024)
            s_img, s_txt, n_used = style_cache[w]
            used_counts.append(n_used)
            with torch.no_grad():
                out_im = emuru.generate(style_text=s_txt, gen_text=c["gt_text"], style_img=s_img, max_new_tokens=48)
            out_im = _tight_crop_horiz(out_im)
            gen_records.append((w, f"t_{c['idx']}", c["gt_text"], out_im))
            if k in (1, 5, 15) and len(saved_samples.get(k, [])) < 8:
                saved_samples.setdefault(k, []).append((c["gt_text"], c["idx"], out_im))
        scores, _ = _score_generation_set(
            gen_records, real_tgt_dir, centroids, manifest["writers"], hwd_m, t_proc, t_mdl, style_enc, Path(f"/tmp/emuru_k{k}")
        )
        scores["delta_cer"] = round(scores["cer_trocr"] - manifest["real_target_trocr_cer"], 4)
        scores["mean_words_in_strip"] = round(sum(used_counts) / max(1, len(used_counts)), 2)
        scores["elapsed_s"] = round(time.perf_counter() - t0, 1)
        results[f"k{k}"] = scores
        print(f"Emuru K={k:2d}: {scores}", flush=True)

    n_vis = min(8, len(saved_samples[5]))
    fig, axes = plt.subplots(n_vis, 4, figsize=(11, 1.15 * n_vis))
    for i in range(n_vis):
        gt, idx, im5 = saved_samples[5][i]
        real_im = Image.open(BytesIO(jpegs[idx])).convert("RGB")
        for j, (im, title) in enumerate([(real_im, f"Real: {gt!r}"), (saved_samples[1][i][2], "Emuru K=1"), (im5, "Emuru K=5"), (saved_samples[15][i][2], "Emuru K=15")]):
            axes[i, j].imshow(im)
            axes[i, j].set_title(title, fontsize=8)
            axes[i, j].axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return results, buf.getvalue()


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=1800)
def eval_strokeflow_v2_and_vae(n_writers: int = 30, n_shards: int = 8) -> tuple[dict, bytes]:
    """Check official VAE HWD floors, calibrate AMR nib_scale on IAM-train, and evaluate StrokeFlow-IC v2 on bench30."""
    import urllib.request
    from dataclasses import replace
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from hwd.datasets import FolderDataset
    from hwd.scores import HWDScore
    from PIL import Image

    from handwriting.data.derender_filter import smooth_savgol_strokes
    from handwriting.eval.amr import estimate_amr_profile, render_amr
    from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
    from handwriting.eval.renderer import render_neutral
    from handwriting.model.conditioning import align_reference
    from handwriting.model.retrieval import select_char_rag_refs
    from handwriting.schema import CanonicalStrokeSample, canonicalize_points
    import synthesize_from_sample as synth

    vol.reload()
    hwd_m = HWDScore(height=32)
    t_proc, t_mdl = _load_trocr()
    style_enc = _load_dp_style_encoder()

    # 1. Measure official SD-1.5 VAE & Emuru VAE round-trip HWD on iam_words (and iam_lines)
    vae_floors = {}
    try:
        vbase = Path("/tmp/vae_check")
        vbase.mkdir(parents=True, exist_ok=True)
        for suite, models in [("iam_lines", ["reference", "diffusionpen_vae", "emuru_vae"])]:
            for m in models:
                z = vbase / f"{suite}__{m}.zip"
                urllib.request.urlretrieve(f"https://github.com/aimagelab/HWD/releases/download/generated/{suite}__{m}.zip", z)
                d = vbase / f"{suite}__{m}"
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(d)
                ch = [p for p in d.iterdir() if p.name != "__MACOSX"]
                if len(ch) == 1 and ch[0].is_dir():
                    d = ch[0]
                if m == "reference":
                    ref_d = FolderDataset(str(d))
                else:
                    vae_floors[f"{suite}__{m}"] = round(float(hwd_m(FolderDataset(str(d)), ref_d)), 4)
        print("Official VAE round-trip HWD:", vae_floors, flush=True)
    except Exception as e:
        vae_floors["error"] = repr(e)[:160]

    # 2. Calibrate AMR nib_scale on the 391 cached IAM-train gate words (never touches test!)
    gate_manifest = json.loads((VOL / "data/iam/amr_gate/manifest.json").read_text())
    train_data = torch.load("/vol/data/iam/train_word_IAM.pt", map_location="cpu", weights_only=False)
    gate_rows = [json.loads(line) for line in open("/vol/data/iam/amr_gate/strokes.jsonl")]
    gate_profs = {int(w): estimate_amr_profile([train_data[i][0] for i in idxs], target_height=64) for w, idxs in gate_manifest["ref_map"].items()}
    cal_dir = Path("/tmp/amr_cal")
    if cal_dir.exists():
        shutil.rmtree(cal_dir)
    (cal_dir / "real").mkdir(parents=True)
    clean_gate = []
    for r in gate_rows:
        npts = sum(len(s) for s in r["strokes"])
        if npts == 0 or (npts >= 480 and npts / max(1, len(r["text"])) > 50):
            continue
        im = _tight_crop_horiz(train_data[int(r["idx"])][0])
        wd = cal_dir / "real" / f"w{int(r['writer_id']):04d}"
        wd.mkdir(exist_ok=True)
        im.save(wd / f"{r['id']}.png")
        pts = np.vstack([np.hstack([np.asarray(s, np.float32), np.r_[np.zeros(len(s)-1), 1.0][:, None].astype(np.float32)]) for s in r["strokes"] if s])
        pts = smooth_savgol_strokes(pts, window=5, polyorder=2)
        pts_yup = pts.copy()
        pts_yup[:, 1] = -pts_yup[:, 1]
        clean_gate.append((r, pts_yup))
    real_gate_ds = FolderDataset(str(cal_dir / "real"))
    nib_cal = {}
    best_scale, best_hwd = 1.0, 999.0
    for scale in (0.60, 0.72, 0.82, 0.92, 1.00):
        sd = cal_dir / f"s_{scale:.2f}"
        sd.mkdir()
        for ri, (r, pts_yup) in enumerate(clean_gate):
            p = gate_profs[int(r["writer_id"])]
            ps = replace(p, nib_width_px=max(1.0, p.nib_width_px * scale), nib_rel_xheight=p.nib_rel_xheight * scale)
            im = Image.fromarray(render_amr(pts_yup, ps, height=64, pad=2, supersample=4, seed=ri))
            wd = sd / f"w{int(r['writer_id']):04d}"
            wd.mkdir(exist_ok=True)
            im.save(wd / f"{r['id']}.png")
        val = float(hwd_m(FolderDataset(str(sd)), real_gate_ds))
        nib_cal[f"{scale:.2f}"] = round(val, 4)
        if val < best_hwd:
            best_hwd, best_scale = val, scale
    del train_data
    print(f"IAM-train AMR nib_scale calibration: {nib_cal} -> best={best_scale}", flush=True)

    # 3. Load bench30 manifest + InkSight-derendered ref strokes + StrokeFlow-IC v2 EMA
    bdir = VOL / "data" / "iam" / f"bench{n_writers}"
    manifest = json.loads((bdir / "manifest.json").read_text())
    jpegs = torch.load(bdir / "payload.pt", map_location="cpu", weights_only=False)
    stroke_map = {}
    for s in range(n_shards):
        for line in open(bdir / f"ref_strokes_s{s:02d}.jsonl"):
            row = json.loads(line)
            stroke_map[row["idx"]] = row

    real_tgt_dir, centroids = _setup_real_eval_dirs(manifest, jpegs, style_enc)
    saved_htr = torch.load("/vol/checkpoints/eval/htr.pt", map_location="cpu", weights_only=True)
    htr = OnlineCTCHTR(CharVocab(saved_htr["tokens"][2:]))
    htr.load_state_dict(saved_htr["state_dict"])
    htr.to("cuda").eval()
    model, _ = synth.load_generator(Path("/vol/runs/champ_v2_static/checkpoints/champ_v2_static/model.pt"), "cuda")
    sampling = dict(solver="euler", nfe=40, cfg_text=2.0, cfg_style=2.5, style_cfg_interval=None, decode_guardrails=False)

    # Convert each derendered ref word to CanonicalStrokeSample + align with CTC HTR
    ref_samples = {}
    for r in manifest["refs"]:
        idx = r["idx"]
        sr = stroke_map.get(idx)
        if not sr or not sr["strokes"]:
            continue
        npts = sum(len(s) for s in sr["strokes"])
        if npts >= 480 and npts / max(1, len(sr["trocr_text"])) > 50:
            continue
        pts_list = [np.hstack([np.asarray(s, np.float32), np.r_[np.zeros(len(s)-1), 1.0][:, None].astype(np.float32)]) for s in sr["strokes"] if s]
        pts = smooth_savgol_strokes(np.vstack(pts_list), window=5, polyorder=2)
        cpts, meta = canonicalize_points(pts[:, :2], pts[:, 2], y_down=True)
        samp = CanonicalStrokeSample(f"iam_{r['writer_id']}", f"ref_{idx}", sr["trocr_text"], cpts, source="inksight", meta=meta)
        ref_samples[idx] = align_reference(samp, htr, confidence=0.0)
    print(f"Usable aligned InkSight test refs: {len(ref_samples)}/{len(manifest['refs'])}", flush=True)

    results = {}
    strat_k5 = None
    saved_samples = {}
    for k in KS:
        # Estimate calibrated AMR profile per writer from their K real ref images
        w_profs = {}
        w_refs = {}
        for w in manifest["writers"]:
            ridxs = manifest["writer_map"][str(w)]["refs"][:k]
            rims = [Image.open(BytesIO(jpegs[i])).convert("RGB") for i in ridxs]
            p = estimate_amr_profile(rims, target_height=64)
            w_profs[w] = replace(p, nib_width_px=max(1.0, p.nib_width_px * best_scale), nib_rel_xheight=p.nib_rel_xheight * best_scale)
            w_refs[w] = [ref_samples[i] for i in ridxs if i in ref_samples]

        for mode in ("icl_first", "icl_rag") if k >= 5 else ("icl_first",):
            t0 = time.perf_counter()
            torch.manual_seed(42)
            gen_amr, gen_raw = [], []
            for w in manifest["writers"]:
                tidxs = manifest["writer_map"][str(w)]["targets"]
                t_objs = [next(t for t in manifest["targets"] if t["idx"] == ti) for ti in tidxs]
                pool = w_refs[w]
                if not pool:
                    continue
                prof = w_profs[w]
                for ti_idx, t_obj in enumerate(t_objs):
                    gt = t_obj["gt_text"]
                    if mode == "icl_rag":
                        sel = select_char_rag_refs(pool, gt, max_tokens=384, max_refs=8, token_len_fn=lambda s: max(4, len(s.text) * 10))
                        chosen_refs = [pool[i] for i in sel] if sel else pool[:5]
                    else:
                        chosen_refs = pool[:8]
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        gen_s = model.sample_many(chosen_refs, [gt], **sampling)[0]
                    amr_im = Image.fromarray(render_amr(gen_s.geometry, prof, height=64, pad=2, supersample=4, seed=t_obj["idx"]))
                    gen_amr.append((w, f"t_{t_obj['idx']}", gt, amr_im))
                    if k == 5 and mode == "icl_rag":
                        raw_im = Image.fromarray(render_neutral(gen_s.geometry, height=64, line_width=1.5, pad=4)).convert("RGB")
                        gen_raw.append((w, f"t_{t_obj['idx']}", gt, raw_im))
                    if mode == "icl_rag" and k in (5, 50) and len(saved_samples.get(k, [])) < 8:
                        saved_samples.setdefault(k, []).append((gt, t_obj["idx"], amr_im))
            sc_amr, per_item = _score_generation_set(
                gen_amr, real_tgt_dir, centroids, manifest["writers"], hwd_m, t_proc, t_mdl, style_enc, Path(f"/tmp/sf_{mode}_k{k}")
            )
            sc_amr["delta_cer"] = round(sc_amr["cer_trocr"] - manifest["real_target_trocr_cer"], 4)
            sc_amr["elapsed_s"] = round(time.perf_counter() - t0, 1)
            results[f"{mode}_k{k}_amr"] = sc_amr
            print(f"StrokeFlow-v2 {mode:9s} K={k:2d} (AMR): {sc_amr}", flush=True)
            if gen_raw:
                sc_raw, _ = _score_generation_set(
                    gen_raw, real_tgt_dir, centroids, manifest["writers"], hwd_m, t_proc, t_mdl, style_enc, Path("/tmp/sf_raw_k5")
                )
                sc_raw["delta_cer"] = round(sc_raw["cer_trocr"] - manifest["real_target_trocr_cer"], 4)
                results["icl_rag_k5_raw"] = sc_raw
                print(f"StrokeFlow-v2 icl_rag   K= 5 (RAW): {sc_raw}", flush=True)
            if k == 5 and mode == "icl_rag":
                # Error stratification!
                def _cer(sub):
                    return round(sum(x[2] for x in sub) / max(1, sum(x[3] for x in sub)), 4)
                vocab_set = set(model.vocab.ids.keys())
                strat_k5 = {
                    "overall": _cer(per_item),
                    "has_repeated_char": _cer([x for x in per_item if any(x[0][i] == x[0][i+1] for i in range(len(x[0])-1))]),
                    "no_repeated_char": _cer([x for x in per_item if not any(x[0][i] == x[0][i+1] for i in range(len(x[0])-1))]),
                    "has_oov_char": _cer([x for x in per_item if any(c not in vocab_set for c in x[0])]),
                    "in_vocab_only": _cer([x for x in per_item if all(c in vocab_set for c in x[0])]),
                    "len_le_4": _cer([x for x in per_item if len(x[0]) <= 4]),
                    "len_5_to_8": _cer([x for x in per_item if 5 <= len(x[0]) <= 8]),
                    "len_ge_9": _cer([x for x in per_item if len(x[0]) >= 9]),
                }
                print("StrokeFlow-v2 K=5 error stratification:", json.dumps(strat_k5), flush=True)

    n_vis = min(8, len(saved_samples.get(5, [])))
    fig, axes = plt.subplots(n_vis, 3, figsize=(9, 1.15 * n_vis))
    for i in range(n_vis):
        gt, idx, im5 = saved_samples[5][i]
        real_im = Image.open(BytesIO(jpegs[idx])).convert("RGB")
        im50 = saved_samples[50][i][2]
        for j, (im, title) in enumerate([(real_im, f"Real: {gt!r}"), (im5, "SF-v2 RAG K=5"), (im50, "SF-v2 RAG K=50")]):
            axes[i, j].imshow(im)
            axes[i, j].set_title(title, fontsize=8)
            axes[i, j].axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return {"vae_floors": vae_floors, "nib_scale_cal": nib_cal, "best_nib_scale": best_scale, "strokeflow_v2": results, "strat_k5": strat_k5}, buf.getvalue()


@app.local_entrypoint()
def main(n_writers: int = 30, n_shards: int = 8):
    manifest = prepare_iam_bench.remote(n_writers=n_writers, targets_per_writer=10)
    export_refs_for_tf.remote(n_writers=n_writers)
    shard_futs = [derender_bench_shard.spawn(i, n_shards, n_writers, 16) for i in range(n_shards)]
    shard_stats = [f.get() for f in shard_futs]
    print("All InkSight shards done:", shard_stats, flush=True)
    # Fan out all 3 evaluators in parallel!
    dp_fut = eval_diffusionpen_kshot.spawn(n_writers=n_writers)
    em_fut = eval_emuru_kshot.spawn(n_writers=n_writers)
    sf_fut = eval_strokeflow_v2_and_vae.spawn(n_writers=n_writers, n_shards=n_shards)

    out_dir = ROOT / "outputs" / "stage3_0"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_writers": n_writers,
        "real_target_trocr_cer": manifest["real_target_trocr_cer"],
        "ref_trocr_cer": manifest["ref_trocr_cer"],
    }
    for name, fut, png_name in [
        ("diffusionpen", dp_fut, "dp_kshot_preview.png"),
        ("emuru", em_fut, "emuru_kshot_preview.png"),
        ("strokeflow_v2", sf_fut, "sf_v2_kshot_preview.png"),
    ]:
        try:
            res, png = fut.get()
            (out_dir / png_name).write_bytes(png)
            summary[name] = res
            (out_dir / "live_bench30_results.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Saved {name} results!", flush=True)
        except Exception as e:
            summary[name] = {"error": repr(e)[:400]}
            print(f"ERROR in {name}: {e}", flush=True)
    (out_dir / "live_bench30_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 3.0 LIVE BENCH30 COMPLETE ===")
    print(json.dumps(summary, indent=2))
