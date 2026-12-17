"""Evaluate any StrokeFlowIC checkpoint(s) on the 34 line-disjoint, calibration-disjoint IAM-val writers (words + lines, K=1/5/15/25, ICL vs. Anchored LoRA)."""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-eval-iam-val")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

# Exact cached PyTorch image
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


def _tight_crop_horiz(pil_img, thresh: int = 250, margin: int = 1):
    import numpy as np
    from PIL import Image

    if pil_img.width < 1 or pil_img.height < 1:
        return Image.new("RGB", (32, 64), (255, 255, 255))
    rgb = pil_img.convert("RGB")
    gray = np.asarray(rgb).mean(axis=2)
    cols = np.flatnonzero(gray.min(axis=0) < thresh)
    if len(cols) < 2:
        return rgb
    return rgb.crop((max(0, int(cols[0]) - margin), 0, min(rgb.width, int(cols[-1]) + 1 + margin), rgb.height))


@app.function(image=torch_image, gpu="L40S", volumes={"/vol": vol}, timeout=1800)
def eval_checkpoint_on_iam_val(
    label: str,
    ckpt_path: str,
    *,
    ks: list[int] = [1, 5, 15, 25],
    max_words_per_writer: int = 10,
    max_lines_per_writer: int = 4,
    nib_scale: float = 0.72,
    run_lora_ks: list[int] = [],
    lora_rank: int = 8,
    lora_steps: int = 150,
    lora_lr: float = 5e-4,
    lora_anchor: float = 0.5,
    lora_targets: list[str] = ["ref_kv", "proj"],
    n_writers_limit: int = 34,
    max_refs_override: int | None = None,
    cfg_text: float = 2.0,
    cfg_style: float = 2.5,
) -> tuple[dict, bytes]:
    from contextlib import nullcontext
    import editdistance
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn.functional as F
    from hwd.datasets import FolderDataset
    from hwd.scores import HWDScore
    from PIL import Image
    from torchvision import transforms
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    from handwriting.data.cache import CachedStrokeDataset
    from handwriting.eval.amr import estimate_amr_profile, format_iam_canvas, render_amr
    from handwriting.model.lora_tta import adapt_writer_lora
    from handwriting.model.retrieval import select_char_rag_refs
    from handwriting.repr.abs_coords import decode_r2_abs
    import synthesize_from_sample as synth

    vol.reload()
    sys.path.insert(0, "/opt/DiffusionPen")
    from feature_extractor import ImageEncoder

    manifest = json.loads((VOL / "data/iam/stage3_1_val/iam_val_manifest.json").read_text())[:n_writers_limit]
    train_data = torch.load("/vol/data/iam/train_word_IAM.pt", map_location="cpu", weights_only=False)
    iam_cache = CachedStrokeDataset("/vol/data/processed/cache/iam_r2_abs")
    cache_lookup = {(s.writer_id, s.sample_id): s for s in iam_cache}
    print(f"[{label}] Loaded {len(manifest)} IAM-val writers, cache={len(cache_lookup)}", flush=True)

    # Load model, TrOCR, HWD, and DiffusionPen MobileNetV2 writer encoder
    model, _ = synth.load_generator(Path(ckpt_path), "cuda")
    max_ref_len = getattr(model, "max_ref_len", 384)
    sampling = dict(solver="euler", nfe=40, cfg_text=cfg_text, cfg_style=cfg_style, style_cfg_interval=None, decode_guardrails=False)
    proc = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to("cuda", dtype=torch.float16).eval()
    hwd_m = HWDScore(height=32)

    enc = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=False, trainable=False)
    sd = torch.load("/vol/checkpoints/sota/diffusionpen/iam_style_diffusionpen.pth", map_location="cpu", weights_only=False)
    md = enc.state_dict()
    md.update({k: v for k, v in sd.items() if k in md and md[k].shape == v.shape})
    enc.load_state_dict(md)
    enc.to("cuda").eval()
    dp_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    def dp_feats(imgs, bs=128):
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                b = torch.stack([dp_tf(format_iam_canvas(im, height=64, max_width=256)) for im in imgs[i : i + bs]]).to("cuda")
                out.append(enc(b).float().cpu())
        return F.normalize(torch.cat(out, dim=0), dim=-1)

    def trocr_cer(imgs, gts, bs=64, max_tok=24):
        ed = ch = ed_s = ch_s = 0
        for i in range(0, len(imgs), bs):
            ck = [im.convert("RGB") for im in imgs[i : i + bs]]
            px = proc(images=ck, return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
            with torch.no_grad():
                ids = trocr.generate(px, max_new_tokens=max_tok, num_beams=1, use_cache=True)
            for gt, pr in zip(gts[i : i + bs], proc.batch_decode(ids, skip_special_tokens=True)):
                g, p = gt.strip(), pr.strip()
                ed += editdistance.eval(p, g)
                ch += max(1, len(g))
                gs, ps = g.strip(" .,;:'\""), p.strip(" .,;:'\"")
                ed_s += editdistance.eval(ps, gs)
                ch_s += max(1, len(gs))
        return ed / max(1, ch), ed_s / max(1, ch_s)

    def se_embed(sample_list):
        with torch.no_grad():
            b = model.prompt([sample_list], ["a"])
            s, _, _ = model.encode_prompt(b)
            return F.normalize(s[0].float().cpu(), dim=-1)

    # Save real target words + compute disjoint real gallery centroids (using the remaining half of ref words? Use all 25+ real refs per writer)
    real_dir = Path("/tmp/iam_val_real")
    if real_dir.exists():
        shutil.rmtree(real_dir)
    real_dir.mkdir(parents=True)
    real_line_dir = Path("/tmp/iam_val_real_lines")
    if real_line_dir.exists():
        shutil.rmtree(real_line_dir)
    real_line_dir.mkdir(parents=True)
    writer_order = [row["writer_id"] for row in manifest]
    w_to_pos = {w: i for i, w in enumerate(writer_order)}
    centroids, amr_centroids, se_centroids = [], [], []
    real_imgs_all, real_gts_all, real_wids_all = [], [], []
    real_line_imgs, real_line_gts = [], []
    st_cache = iam_cache.stats
    for row in manifest:
        w = row["writer_id"]
        wid_str = f"iam_{w:03d}"
        wdir = real_dir / f"w{w:04d}"
        wdir.mkdir(exist_ok=True)
        wldir = real_line_dir / f"w{w:04d}"
        r_idxs_all = row["ref_iam_idxs"][:25]
        ref_ims = [_tight_crop_horiz(train_data[i][0]) for i in r_idxs_all]
        centroids.append(F.normalize(dp_feats(ref_ims).mean(0), dim=-1))
        r_cs = [cache_lookup[(wid_str, f"iam_w_{i}")] for i in r_idxs_all if (wid_str, f"iam_w_{i}") in cache_lookup]
        p_all = estimate_amr_profile(ref_ims, target_height=64)
        prof_all = replace(p_all, nib_width_px=max(1.0, p_all.nib_width_px * nib_scale), nib_rel_xheight=p_all.nib_rel_xheight * nib_scale)
        ref_amr_ims = [
            Image.fromarray(render_amr(decode_r2_abs(st_cache.normalize(cs.geom, cs.pen), len(cs.text), st_cache), prof_all, height=64, pad=2, supersample=4, seed=idx))
            for idx, cs in enumerate(r_cs)
        ]
        amr_centroids.append(F.normalize(dp_feats(ref_amr_ims).mean(0), dim=-1))
        se_centroids.append(se_embed(r_cs))
        for ti, gt in zip(row["tgt_word_idxs"][:max_words_per_writer], row["tgt_word_texts"][:max_words_per_writer]):
            im = _tight_crop_horiz(train_data[ti][0])
            im.save(wdir / f"t_{ti}.png")
            real_imgs_all.append(im)
            real_gts_all.append(gt)
            real_wids_all.append(w)
        # Stitch real target line images horizontally for real line CER comparison
        for li, (lt, wids) in enumerate(zip(row["tgt_line_texts"][:max_lines_per_writer], row["tgt_line_word_ids"][:max_lines_per_writer])):
            crops = [_tight_crop_horiz(train_data[int(sid.split("_")[-1])][0]) for sid in wids]
            total_w = sum(c.width for c in crops) + 18 * max(0, len(crops) - 1)
            strip = Image.new("RGB", (max(8, total_w), 64), "white")
            x = 0
            for c in crops:
                strip.paste(c, (x, 0))
                x += c.width + 18
            wldir.mkdir(exist_ok=True)
            strip.save(wldir / f"l_{li}.png")
            real_line_imgs.append(strip)
            real_line_gts.append(lt)
    cent_mat = torch.stack(centroids, dim=0)
    amr_cent_mat = torch.stack(amr_centroids, dim=0)
    se_cent_mat = torch.stack(se_centroids, dim=0)
    real_ds = FolderDataset(str(real_dir))
    real_line_ds = FolderDataset(str(real_line_dir)) if real_line_imgs else None
    real_word_cer, real_word_cer_s = trocr_cer(real_imgs_all, real_gts_all, max_tok=24)
    real_line_cer, real_line_cer_s = trocr_cer(real_line_imgs, real_line_gts, max_tok=64) if real_line_imgs else (0.0, 0.0)
    r_feats = dp_feats(real_imgs_all)
    r_sims = r_feats @ cent_mat.T
    real_top1 = sum(int(r_sims[i].argmax()) == w_to_pos[w] for i, w in enumerate(real_wids_all)) / len(real_wids_all)
    print(f"[{label}] Real IAM-val oracle: word_cer={real_word_cer:.4f} (strip={real_word_cer_s:.4f}), line_cer={real_line_cer:.4f}, dp_top1={real_top1:.4f}", flush=True)

    # Also score independent HWD VGG-16 writer-ID centroids? (Add in Stage 3.3; here HWD + DP Top-1/Top-5 + TrOCR CER!)
    report = {
        "label": label,
        "ckpt_path": ckpt_path,
        "n_writers": len(manifest),
        "n_target_words": len(real_imgs_all),
        "n_target_lines": len(real_line_imgs),
        "real_word_cer": round(real_word_cer, 4),
        "real_word_cer_strip": round(real_word_cer_s, 4),
        "real_line_cer": round(real_line_cer, 4),
        "real_line_cer_strip": round(real_line_cer_s, 4),
        "real_word_top1": round(real_top1, 4),
        "cfg": [cfg_text, cfg_style],
        "words": {},
        "lines": {},
    }
    vis_words = {}
    vis_lines = []

    for k in ks:
        for use_lora in ([False, True] if k in run_lora_ks else [False]):
            tag = f"k{k}_{'lora' if use_lora else 'icl'}"
            t0 = time.perf_counter()
            torch.manual_seed(42)
            gen_dir = Path(f"/tmp/gen_{tag}")
            gen_line_dir = Path(f"/tmp/gen_lines_{tag}")
            for d in (gen_dir, gen_line_dir):
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True)
            g_imgs, g_gts, g_wids, g_se = [], [], [], []
            gl_imgs, gl_gts = [], []
            ref_counts = []
            for row in manifest:
                w = row["writer_id"]
                wid_str = f"iam_{w:03d}"
                r_idxs = row["ref_iam_idxs"][:k]
                r_ims = [_tight_crop_horiz(train_data[i][0]) for i in r_idxs]
                p = estimate_amr_profile(r_ims, target_height=64)
                prof = replace(p, nib_width_px=max(1.0, p.nib_width_px * nib_scale), nib_rel_xheight=p.nib_rel_xheight * nib_scale)
                pool = [cache_lookup[(wid_str, f"iam_w_{i}")] for i in r_idxs if (wid_str, f"iam_w_{i}") in cache_lookup]
                if not pool:
                    raise RuntimeError(f"Empty cached ref pool for {wid_str}")
                ctx = (
                    adapt_writer_lora(
                        model,
                        pool,
                        steps=lora_steps,
                        rank=lora_rank,
                        lr=lora_lr,
                        prior_weight=0.05,
                        target_modules=tuple(lora_targets),
                        anchor_weight=lora_anchor,
                        amp_bf16=True,
                    )
                    if (use_lora and len(pool) >= 2)
                    else nullcontext()
                )
                wdir = gen_dir / f"w{w:04d}"
                wdir.mkdir(exist_ok=True)
                wldir = gen_line_dir / f"w{w:04d}"
                if max_refs_override is not None:
                    max_refs = max_refs_override
                elif max_ref_len >= 1024:
                    max_refs = 15
                else:
                    max_refs = 10
                with ctx:
                    for wi_t, (ti, gt) in enumerate(zip(row["tgt_word_idxs"][:max_words_per_writer], row["tgt_word_texts"][:max_words_per_writer])):
                        sel = select_char_rag_refs(pool, gt, max_tokens=max_ref_len, max_refs=max_refs, token_len_fn=lambda s: len(s.pen), allow_overflow=True)
                        chosen = [pool[i] for i in sel] if sel else pool[:max_refs]
                        ref_counts.append(len(chosen))
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            gs = model.sample_many(chosen, [gt], style_refs=pool, **sampling)[0]
                        im = Image.fromarray(render_amr(gs.geometry, prof, height=64, pad=2, supersample=4, seed=ti))
                        im.save(wdir / f"t_{ti}.png")
                        g_imgs.append(im)
                        g_gts.append(gt)
                        g_wids.append(w)
                        g_se.append(se_embed([gs]))
                        if k in (5, 25) and not use_lora and wi_t == 0 and len(vis_words.get(k, [])) < 8:
                            vis_words.setdefault(k, []).append((w, gt, _tight_crop_horiz(train_data[ti][0]), im))
                    if k in (5, 25):
                        for li, (lt, wids_l) in enumerate(zip(row["tgt_line_texts"][:max_lines_per_writer], row["tgt_line_word_ids"][:max_lines_per_writer])):
                            sel = select_char_rag_refs(pool, lt, max_tokens=max_ref_len, max_refs=max_refs, token_len_fn=lambda s: len(s.pen), allow_overflow=True)
                            chosen = [pool[i] for i in sel] if sel else pool[:max_refs]
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                                gs = model.sample_many(chosen, [lt], style_refs=pool, **sampling)[0]
                            im = Image.fromarray(render_amr(gs.geometry, prof, height=64, pad=4, supersample=4, seed=10000 + w * 100 + li))
                            wldir.mkdir(exist_ok=True)
                            im.save(wldir / f"l_{li}.png")
                            gl_imgs.append(im)
                            gl_gts.append(lt)
                            if k == 25 and not use_lora and li == 0 and len(vis_lines) < 4:
                                crops = [_tight_crop_horiz(train_data[int(sid.split("_")[-1])][0]) for sid in wids_l]
                                tw = sum(c.width for c in crops) + 18 * max(0, len(crops) - 1)
                                strip = Image.new("RGB", (max(8, tw), 64), "white")
                                xx = 0
                                for c in crops:
                                    strip.paste(c, (xx, 0))
                                    xx += c.width + 18
                                vis_lines.append((w, lt, strip, im))
            hwd_v = float(hwd_m(FolderDataset(str(gen_dir)), real_ds))
            w_cer, w_cer_s = trocr_cer(g_imgs, g_gts, max_tok=24)
            feats = dp_feats(g_imgs)
            sims = feats @ cent_mat.T
            amr_sims = feats @ amr_cent_mat.T
            se_mat = torch.stack(g_se, dim=0)
            se_sims = se_mat @ se_cent_mat.T
            top1 = sum(int(sims[i].argmax()) == w_to_pos[w] for i, w in enumerate(g_wids)) / len(g_wids)
            top5 = sum(w_to_pos[w] in torch.argsort(sims[i], descending=True)[:5].tolist() for i, w in enumerate(g_wids)) / len(g_wids)
            cos = float(sum(float(sims[i, w_to_pos[w]]) for i, w in enumerate(g_wids)) / len(g_wids))
            amr_top1 = sum(int(amr_sims[i].argmax()) == w_to_pos[w] for i, w in enumerate(g_wids)) / len(g_wids)
            amr_cos = float(sum(float(amr_sims[i, w_to_pos[w]]) for i, w in enumerate(g_wids)) / len(g_wids))
            se_top1 = sum(int(se_sims[i].argmax()) == w_to_pos[w] for i, w in enumerate(g_wids)) / len(g_wids)
            # Writer-level pooled SE Top-1 across each writer's generated target words
            w_hits = 0
            for wi, w in enumerate(writer_order):
                idxs_w = [i for i, gw in enumerate(g_wids) if gw == w]
                if idxs_w:
                    agg = F.normalize(se_mat[idxs_w].mean(0), dim=-1)
                    if int((agg @ se_cent_mat.T).argmax()) == wi:
                        w_hits += 1
            se_w_top1 = w_hits / max(1, len(writer_order))
            report["words"][tag] = {
                "hwd": round(hwd_v, 4),
                "cer": round(w_cer, 4),
                "delta_cer": round(w_cer - real_word_cer, 4),
                "cer_strip": round(w_cer_s, 4),
                "delta_cer_strip": round(w_cer_s - real_word_cer_s, 4),
                "top1": round(top1, 4),
                "top5": round(top5, 4),
                "cos": round(cos, 4),
                "dp_amr_top1": round(amr_top1, 4),
                "dp_amr_cos": round(amr_cos, 4),
                "se_top1": round(se_top1, 4),
                "se_writer_top1": round(se_w_top1, 4),
                "avg_refs_used": round(float(np.mean(ref_counts)), 2) if ref_counts else 0.0,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            print(f"[{label}] WORDS {tag:8s}: {report['words'][tag]}", flush=True)
            if gl_imgs:
                l_cer, l_cer_s = trocr_cer(gl_imgs, gl_gts, max_tok=64)
                l_hwd = float(hwd_m(FolderDataset(str(gen_line_dir)), real_line_ds)) if real_line_ds is not None else 0.0
                report["lines"][tag] = {
                    "hwd": round(l_hwd, 4),
                    "cer": round(l_cer, 4),
                    "delta_cer": round(l_cer - real_line_cer, 4),
                    "cer_strip": round(l_cer_s, 4),
                    "delta_cer_strip": round(l_cer_s - real_line_cer_s, 4),
                    "n": len(gl_imgs),
                }
                print(f"[{label}] LINES {tag:8s}: {report['lines'][tag]}", flush=True)

    # Preview grid: up to 8 distinct writers' words (Real | K=5 | K=25) + 4 distinct writers' lines (Real vs K=25, full width)
    from matplotlib.gridspec import GridSpec

    n_w = min(8, len(vis_words.get(5, [])))
    n_l = min(4, len(vis_lines))
    total_rows = max(1, n_w + 2 * n_l)
    fig = plt.figure(figsize=(11.5, 1.15 * total_rows))
    gs_grid = GridSpec(total_rows, 3, figure=fig)
    for i in range(n_w):
        w_id, gt, r_im, im5 = vis_words[5][i]
        im25 = vis_words[25][i][3] if 25 in vis_words and i < len(vis_words[25]) else im5
        for j, (im, title) in enumerate([(r_im, f"w{w_id} Real: {gt!r}"), (im5, f"{label} K=5"), (im25, f"{label} K=25")]):
            ax = fig.add_subplot(gs_grid[i, j])
            ax.imshow(im)
            ax.set_title(title, fontsize=8.5)
            ax.axis("off")
    for li, (w_id, lt, r_strip, lim) in enumerate(vis_lines[:n_l]):
        ax_r = fig.add_subplot(gs_grid[n_w + 2 * li, :])
        ax_r.imshow(r_strip)
        ax_r.set_title(f"w{w_id} REAL LINE: {lt!r}", fontsize=8.5, loc="left")
        ax_r.axis("off")
        ax_g = fig.add_subplot(gs_grid[n_w + 2 * li + 1, :])
        ax_g.imshow(lim)
        ax_g.set_title(f"w{w_id} {label} K=25 LINE", fontsize=8.5, loc="left")
        ax_g.axis("off")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return report, buf.getvalue()


@app.local_entrypoint()
def main(
    label: str = "v3_gate",
    ckpt_path: str = "/vol/runs/v3_stage3_1_gate/checkpoints/v3_stage3_1_gate/model.pt",
    also_v2: bool = True,
    run_lora: bool = False,
    ks: str = "1,5,15,25",
    lora_ks: str = "15,25",
    lora_rank: int = 8,
    lora_steps: int = 150,
    lora_lr: float = 5e-4,
    lora_anchor: float = 0.5,
    lora_targets: str = "ref_kv,proj",
    cfg_text: float = 2.0,
    cfg_style: float = 2.5,
    max_refs: int = 0,
    n_writers: int = 34,
):
    k_list = [int(x) for x in ks.split(",") if x.strip()]
    l_ks = [int(x) for x in lora_ks.split(",") if x.strip()] if run_lora else []
    l_targets = [x.strip() for x in lora_targets.split(",") if x.strip()]
    futs = [
        (
            label,
            eval_checkpoint_on_iam_val.spawn(
                label,
                ckpt_path,
                ks=k_list,
                run_lora_ks=l_ks,
                lora_rank=lora_rank,
                lora_steps=lora_steps,
                lora_lr=lora_lr,
                lora_anchor=lora_anchor,
                lora_targets=l_targets,
                cfg_text=cfg_text,
                cfg_style=cfg_style,
                max_refs_override=(max_refs if max_refs > 0 else None),
                n_writers_limit=n_writers,
            ),
        )
    ]
    if also_v2:
        futs.append(
            (
                "v2_zero_iam",
                eval_checkpoint_on_iam_val.spawn(
                    "v2_zero_iam",
                    "/vol/runs/champ_v2_static/checkpoints/champ_v2_static/model.pt",
                    ks=k_list,
                    max_refs_override=8,
                ),
            )
        )
    out_dir = ROOT / "outputs" / "stage3_1" / f"eval_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, fut in futs:
        rep, png = fut.get()
        summary[name] = rep
        (out_dir / f"{name}_preview.png").write_bytes(png)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
