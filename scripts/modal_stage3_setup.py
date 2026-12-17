"""Stage 3.0 bootstrap: cache IAM splits, DiffusionPen weights, and HWD official SOTA releases on Modal."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
VOL = Path("/vol")

app = modal.App("handwriting-stage3-setup")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)

setup_image = (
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
    .run_commands("python -c 'from hwd.datasets import FolderDataset; from hwd.scores import HWDScore, CERScore, BFIDScore; print(\"HWD OK\")'")
    .env({"HF_HOME": "/vol/cache/hf", "TORCH_HOME": "/vol/cache/torch", "MPLBACKEND": "Agg"})
)


def _download_hf(repo_id: str, filename: str, dest: Path) -> Path:
    import shutil
    from huggingface_hub import hf_hub_download

    if dest.exists() and dest.stat().st_size > 0:
        print(f"Cached: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id}/{filename} -> {dest}...", flush=True)
    cached = Path(hf_hub_download(repo_id=repo_id, filename=filename)).resolve()
    shutil.copy2(cached, dest)
    print(f"Saved: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


@app.function(
    image=setup_image,
    cpu=4,
    memory=16384,
    volumes={"/vol": vol},
    timeout=1800,
)
def fetch_and_inspect_iam():
    import torch

    sys.path.insert(0, "/opt/DiffusionPen")
    iam_dir = VOL / "data" / "iam"
    dp_dir = VOL / "checkpoints" / "sota" / "diffusionpen"

    files = [
        ("konnik/DiffusionPen", "saved_iam_data/test_word_IAM.pt", iam_dir / "test_word_IAM.pt"),
        ("konnik/DiffusionPen", "saved_iam_data/train_word_IAM.pt", iam_dir / "train_word_IAM.pt"),
        ("konnik/DiffusionPen", "diffusionpen_iam_model_path/models/ema_ckpt.pt", dp_dir / "ema_ckpt.pt"),
        ("konnik/DiffusionPen", "style_models/iam_style_diffusionpen.pth", dp_dir / "iam_style_diffusionpen.pth"),
    ]
    for repo, remote, local in files:
        _download_hf(repo, remote, local)
    vol.commit()

    summary = {}
    for split in ("test", "train"):
        path = iam_dir / f"{split}_word_IAM.pt"
        obj = torch.load(path, map_location="cpu", weights_only=False)
        info = {"type": str(type(obj))}
        if hasattr(obj, "__len__"):
            info["len"] = len(obj)
            sample = obj[0] if len(obj) > 0 else None
            if isinstance(sample, (tuple, list)):
                info["item_types"] = [str(type(x)) for x in sample]
                info["item_repr"] = [
                    f"tensor{tuple(x.shape)}:{x.dtype}"
                    if hasattr(x, "shape")
                    else (f"PIL{x.size}:{x.mode}" if hasattr(x, "size") else repr(x)[:80])
                    for x in sample
                ]
            elif isinstance(sample, dict):
                info["keys"] = {k: str(type(v)) for k, v in sample.items()}
                info["sample_repr"] = {k: repr(v)[:80] for k, v in sample.items()}
            else:
                info["sample_repr"] = repr(sample)[:120]
            # Try extracting writer counts if standard tuple or dict or list of [img, text, wid]
            wids = []
            lens = []
            for item in obj:
                if isinstance(item, (tuple, list)) and len(item) >= 3:
                    w = item[2]
                    w = int(w.item()) if hasattr(w, "item") else str(w)
                    wids.append(w)
                    lens.append(len(str(item[1])))
                elif isinstance(item, dict):
                    w = item.get("writer_id", item.get("wid", item.get("writer")))
                    if w is not None:
                        wids.append(str(w))
                    t = item.get("text", item.get("label", item.get("transcription")))
                    if t is not None:
                        lens.append(len(str(t)))
            if wids:
                c = Counter(wids)
                vals = sorted(c.values())
                info["num_writers"] = len(c)
                info["words_per_writer"] = {
                    "min": vals[0],
                    "p10": vals[int(0.1 * len(vals))],
                    "median": vals[len(vals) // 2],
                    "max": vals[-1],
                    "ge_15": sum(v >= 15 for v in vals),
                    "ge_25": sum(v >= 25 for v in vals),
                    "ge_50": sum(v >= 50 for v in vals),
                    "ge_60": sum(v >= 60 for v in vals),
                }
            if lens:
                info["mean_word_len"] = round(sum(lens) / len(lens), 2)
        elif isinstance(obj, dict):
            info["keys"] = list(obj.keys())[:20]
        summary[split] = info
        print(f"IAM {split}: {json.dumps(info, indent=2)}", flush=True)

    # Also inspect CVL download separately in Stage 3.1; here save summary.
    out = VOL / "data" / "iam" / "schema_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    vol.commit()
    return summary


@app.function(
    image=setup_image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=1800,
)
def score_official_hwd_leaderboard():
    """Download official aimagelab/HWD generated releases and score exact HWD, BFID, and TrOCR CER."""
    import urllib.request

    from hwd.datasets import FolderDataset
    from hwd.scores import BFIDScore, CERScore, HWDScore

    base = VOL / "data" / "hwd_bench"
    base.mkdir(parents=True, exist_ok=True)
    release_url = "https://github.com/aimagelab/HWD/releases/download/generated"

    suites = {
        "iam_words": ["reference", "diffusionpen", "emuru", "onedm", "vatrpp", "vatr", "hwt"],
        "iam_lines": ["reference", "emuru", "emuru_font2_tune", "diffusionpen", "onedm", "vatrpp"],
    }

    def ensure_zip(name: str) -> Path:
        folder = base / name
        if folder.exists() and any(folder.iterdir()):
            return folder
        zpath = base / f"{name}.zip"
        if not zpath.exists():
            print(f"Downloading {name}.zip...", flush=True)
            urllib.request.urlretrieve(f"{release_url}/{name}.zip", zpath)
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(folder)
        # Flatten if zip wrapped inside single subfolder
        children = [p for p in folder.iterdir() if p.name != "__MACOSX"]
        if len(children) == 1 and children[0].is_dir() and not (folder / "transcriptions.json").exists():
            sub = children[0]
            if (sub / "transcriptions.json").exists() or any(p.is_dir() for p in sub.iterdir()):
                tmp = base / f"{name}__tmp"
                sub.rename(tmp)
                import shutil
                shutil.rmtree(folder)
                tmp.rename(folder)
        zpath.unlink(missing_ok=True)
        return folder

    def _to_cuda(metric):
        if hasattr(metric, "to"):
            try:
                return metric.to("cuda")
            except Exception:
                pass
        if hasattr(metric, "backbone") and hasattr(metric.backbone, "to"):
            metric.backbone = metric.backbone.to("cuda")
        return metric

    hwd_metric = _to_cuda(HWDScore(height=32))
    bfid_metric = _to_cuda(BFIDScore(height=32))
    cer_metric = _to_cuda(CERScore(height=64))

    results = {}
    for suite, models in suites.items():
        results[suite] = {}
        ref_dir = ensure_zip(f"{suite}__reference")
        ref_ds = FolderDataset(str(ref_dir))
        print(f"=== Suite {suite}: ref_samples={len(ref_ds)} ===", flush=True)
        ref_cer = None
        for model_name in models:
            try:
                mdir = ensure_zip(f"{suite}__{model_name}")
                ds = FolderDataset(str(mdir))
                row = {"n": len(ds)}
                if model_name == "reference":
                    row["hwd"] = 0.0
                    row["bfid"] = 0.0
                else:
                    row["hwd"] = float(hwd_metric(ds, ref_ds))
                    row["bfid"] = float(bfid_metric(ds, ref_ds))
                try:
                    row["cer"] = float(cer_metric(ds))
                except Exception as e:
                    row["cer_err"] = str(e)[:120]
                if model_name == "reference" and "cer" in row:
                    ref_cer = row["cer"]
                if ref_cer is not None and "cer" in row:
                    row["delta_cer"] = round(row["cer"] - ref_cer, 5)
                results[suite][model_name] = row
                print(f"  {suite}/{model_name:18s}: {row}", flush=True)
            except Exception as e:
                results[suite][model_name] = {"error": repr(e)[:200]}
                print(f"  {suite}/{model_name:18s}: ERROR {e}", flush=True)
    out = VOL / "data" / "hwd_bench" / "official_leaderboard.json"
    out.write_text(json.dumps(results, indent=2))
    vol.commit()
    return results


@app.local_entrypoint()
def main():
    iam_fut = fetch_and_inspect_iam.spawn()
    hwd_fut = score_official_hwd_leaderboard.spawn()
    iam_summary = iam_fut.get()
    hwd_results = hwd_fut.get()
    out_dir = ROOT / "outputs" / "stage3_0"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "iam_schema.json").write_text(json.dumps(iam_summary, indent=2) + "\n")
    (out_dir / "official_hwd_leaderboard.json").write_text(json.dumps(hwd_results, indent=2) + "\n")
    print("\n=== DONE ===")
    print("IAM schema:", json.dumps(iam_summary, indent=2))
    print("Official HWD leaderboard:", json.dumps(hwd_results, indent=2))
