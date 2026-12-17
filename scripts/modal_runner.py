"""Sync frozen inputs and run independent handwriting experiments on Modal GPUs."""

import json
import math
import os
import subprocess
import sys
import threading
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
MOUNT = Path("/vol")
INPUTS = ("data/processed/brush", "data/processed/cache", "checkpoints/eval")
ARTIFACTS = {"metrics.json", "config.yaml", "audit_grid.png"}
CURVE = {"adaptation_curve.json", "adaptation_curve.png"}
COLUMNS = (
    "cer_overall",
    "cer_seen",
    "cer_unseen",
    "unseen_to_seen_cer_ratio",
    "writer_top1",
    "writer_cos_sim",
    "lift_rate_gen",
    "lift_rate_raw",
    "moment_err_baseline",
    "train_time_s",
)

app = modal.App("handwriting-research")
vol = modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "numpy",
        "scipy",
        "einops",
        "scikit-learn",
        "pymupdf",
        "pillow",
        "matplotlib",
        "pyyaml",
        "svgwrite",
        "pytest",
    )
    .env({"PYTHONPATH": "/app/src", "MPLBACKEND": "Agg"})
)
for directory in ("src", "scripts", "configs"):
    image = image.add_local_dir(
        ROOT / directory, f"/app/{directory}", ignore=["**/__pycache__/**", "**/*.pyc"]
    )
for filename in ("pyproject.toml", "experiments/brush_split_hash.json"):
    image = image.add_local_file(ROOT / filename, f"/app/{filename}")


def split_hash():
    return json.loads((ROOT / "experiments/brush_split_hash.json").read_text())["split_hash"]


def _extra_cache_paths(cfg):
    return [str(MOUNT / path) for path in cfg.get("extra_cache_dirs") or ()]


def sync_data():
    """Volume paths are relative to the mount. Never replace an existing input."""
    existing = {entry.path.lstrip("/"): entry.size for entry in vol.listdir("/", recursive=True)}
    pending = []
    for directory in INPUTS:
        source = ROOT / directory
        if not source.is_dir():
            raise FileNotFoundError(source)
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            remote = path.relative_to(ROOT).as_posix()
            if remote not in existing:
                pending.append((path, "/" + remote))
            elif existing[remote] != path.stat().st_size:
                raise ValueError(f"volume input size differs for {remote}")
    if pending:
        with vol.batch_upload(force=False) as batch:
            for path, remote in pending:
                batch.put_file(path, remote)
    print(f"Uploaded {len(pending)} new input files.")


MODAL_GPU = os.environ.get("MODAL_GPU", "L40S")


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=4,
    memory=16384,
    volumes={"/vol": vol},
    timeout=43200,
    min_containers=0,
    single_use_containers=True,
)
def run_experiment_remote(
    config,
    exp_id,
    max_steps,
    max_targets_per_writer,
    split,
    init_checkpoint=None,
    eval_only=False,
    kill_step=None,
    min_style_top1=None,
    sampling_overrides=None,
    resume=False,
    save_every=None,
):
    """Persist the full run and send only the comparison artifacts back to the caller."""
    from handwriting.experiment import read_config, valid_exp_id

    if not valid_exp_id(exp_id):
        raise ValueError("invalid or reserved experiment ID")
    cfg = read_config(ROOT / config)
    frozen = json.loads((MOUNT / INPUTS[0] / "splits.json").read_text())
    if frozen["split_hash"] != split_hash():
        raise ValueError("volume does not match committed BRUSH split")
    root = MOUNT / "runs" / exp_id
    command = [
        sys.executable,
        "-u",
        "scripts/run_experiment.py",
        "--config",
        config,
        "--exp-id",
        exp_id,
        "--data-dir",
        str(MOUNT / INPUTS[0]),
        "--eval-dir",
        str(MOUNT / INPUTS[2]),
        "--device",
        "cuda",
        "--no-ledger",
        "--output-root",
        str(root),
        "--max-targets-per-writer",
        str(max_targets_per_writer),
        "--split",
        split,
    ]
    # MDN and legacy relative-coordinate arms train from raw R1/R2 samples.
    if cfg.get("cache_dir"):
        command.extend(["--cache-dir", str(MOUNT / INPUTS[1])])
    if cfg.get("extra_cache_dirs"):
        command.extend(["--extra-cache-dirs", *_extra_cache_paths(cfg)])
    if max_steps is not None:
        command.extend(["--max-steps", str(max_steps)])
    if init_checkpoint:
        command.extend(["--init-checkpoint", init_checkpoint])
    if resume:
        command.extend(["--resume-checkpoint", "auto"])
    if save_every is not None:
        command.extend(["--save-every", str(save_every)])
    for key, value in (sampling_overrides or {}).items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    if eval_only:
        command.append("--eval-only")
    if kill_step is not None:
        command.extend(["--kill-step", str(kill_step)])
    if min_style_top1 is not None:
        command.extend(["--min-style-top1", str(min_style_top1)])
    stop = threading.Event()

    def commit_periodically():
        while not stop.wait(600):
            try:
                vol.commit()
            except Exception as exc:
                print(f"Periodic volume commit failed for {exp_id}: {exc}", flush=True)

    thread = threading.Thread(target=commit_periodically, daemon=True)
    thread.start()
    try:
        subprocess.run(command, cwd=ROOT, check=True)
    finally:
        stop.set()
        thread.join()
    vol.commit()
    output = root / "outputs" / exp_id
    names = ARTIFACTS | CURVE if cfg.get("sweep_k") else ARTIFACTS
    files = {name: (output / name).read_bytes() for name in names}
    return exp_id, json.loads(files["metrics.json"]), files


def save_result(exp_id, metrics, files, expected, commit):
    """Validate before publishing a complete directory or touching the ledger."""
    import yaml
    from PIL import Image

    cfg = yaml.safe_load(files["config.yaml"])
    if expected.get("auto_num_train_writers") and not expected.get("eval_only"):
        writers = cfg.get("train_writer_ids", [])
        if writers and len(set(writers)) == len(writers):
            expected = expected | {
                "model_args": dict(expected["model_args"], num_train_writers=len(writers))
            }
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{exp_id} returned an unexpected configuration or split")
    names = ARTIFACTS | CURVE if cfg.get("sweep_k") else ARTIFACTS
    if set(files) != names:
        raise ValueError(f"{exp_id} returned unexpected artifacts")
    if (
        json.loads(files["metrics.json"]) != metrics
        or not set(COLUMNS).issubset(metrics)
        or not all(type(v) in (float, int) and math.isfinite(v) for v in metrics.values())
    ):
        raise ValueError(f"{exp_id} returned invalid metrics")
    if cfg.get("sweep_k"):
        curve = json.loads(files["adaptation_curve.json"])
        if [row["k"] for row in curve] != cfg["sweep_k"]:
            raise ValueError(f"{exp_id} returned an incomplete K sweep")
    for name in names:
        if name.endswith(".png"):
            with Image.open(BytesIO(files[name]), formats=["PNG"]) as png:
                png.verify()

    relative = Path("outputs") / exp_id
    output = ROOT / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        for name, data in files.items():
            (Path(tmp) / name).write_bytes(data)
        if expected.get("resume_checkpoint") and output.is_dir():
            for name in files:
                (Path(tmp) / name).replace(output / name)
        else:
            Path(tmp).rename(output)
    if commit:
        from handwriting.eval.suite import append_ledger_row

        append_ledger_row(
            exp_id,
            commit,
            relative / "config.yaml",
            cfg["split_hash"],
            metrics,
            relative / "audit_grid.png",
            ROOT / "experiments/ledger.jsonl",
        )


def print_comparison(results):
    labels = ["unseen/seen" if key == "unseen_to_seen_cer_ratio" else key for key in COLUMNS]
    print("| exp_id | " + " | ".join(labels) + " |")
    print("| --- |" + " ---: |" * len(labels))
    for exp_id, metrics in results.items():
        print(f"| {exp_id} | " + " | ".join(f"{metrics[k]:.4f}" for k in COLUMNS) + " |")


@app.local_entrypoint()
def main(
    configs: str = "",
    sync_only: bool = False,
    skip_sync: bool = False,
    max_steps: int | None = None,
    max_targets_per_writer: int = 15,
    split: str = "",
    exp_suffix: str = "",
    append_ledger: bool = True,
    init_checkpoint: str = "",
    cfg_text: float | None = None,
    cfg_style: float | None = None,
    pen_threshold: float | None = None,
    eval_only: bool = False,
    kill_step: int | None = None,
    min_style_top1: float | None = None,
    gpu: str = "L40S",
    resume: bool = False,
    save_every: int | None = None,
):
    if sync_only:
        if skip_sync:
            raise ValueError("--sync-only conflicts with --skip-sync")
        sync_data()
        return
    if not configs.strip():
        raise ValueError("provide --configs or --sync-only")
    if save_every is not None and save_every < 0:
        raise ValueError("save_every must be nonnegative")
    if (
        split not in ("", "val", "test")
        or max_targets_per_writer < 1
        or (max_steps is not None and max_steps < 1)
    ):
        raise ValueError("expected val/test and positive run limits")

    # The Modal CLI may use a different Python environment from the training venv.
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from handwriting.experiment import read_config, valid_exp_id

    ledger = ROOT / "experiments/ledger.jsonl"
    taken = (
        {json.loads(line)["exp_id"] for line in ledger.read_text().splitlines()}
        if ledger.exists()
        else set()
    )
    jobs, expected = [], {}
    overrides = {
        key: value
        for key, value in dict(
            cfg_text=cfg_text, cfg_style=cfg_style, pen_threshold=pen_threshold
        ).items()
        if value is not None
    }
    for item in configs.split(","):
        path = (ROOT / item.strip()).resolve()
        if path.suffix != ".yaml" or not path.is_relative_to(ROOT / "configs"):
            raise ValueError(f"expected a YAML path under configs/: {item}")
        cfg = read_config(path)
        if init_checkpoint:
            cfg["init_checkpoint"] = init_checkpoint
        if overrides:
            if cfg["model"] != "strokeflow_ic" or not all(map(math.isfinite, overrides.values())):
                raise ValueError("evaluation overrides require finite StrokeFlow settings")
            cfg.setdefault("sampling", {}).update(overrides)
            if cfg_text is not None or cfg_style is not None:
                cfg.pop("cfg_sweep", None)
        if eval_only:
            cfg["eval_only"] = True
        if resume and cfg.get("eval_only"):
            raise ValueError("cannot resume an evaluation-only run")
        if cfg.get("eval_only") and not cfg.get("init_checkpoint"):
            raise ValueError("--eval-only requires --init-checkpoint")
        if kill_step is not None:
            cfg["kill_step"] = kill_step
        if min_style_top1 is not None:
            cfg["min_style_top1"] = min_style_top1
        exp_id = cfg["exp_id"] + exp_suffix
        if not valid_exp_id(exp_id):
            raise ValueError("invalid or reserved experiment ID")
        if exp_id in taken or (not resume and (ROOT / "outputs" / exp_id).exists()):
            raise ValueError(f"duplicate experiment {exp_id}, choose a new --exp-suffix")
        taken.add(exp_id)
        eval_split = split or cfg.get("eval_split", "val")
        jobs.append(
            (
                path.relative_to(ROOT).as_posix(),
                exp_id,
                max_steps,
                max_targets_per_writer,
                eval_split,
                cfg.get("init_checkpoint"),
                cfg.get("eval_only", False),
                kill_step,
                min_style_top1,
                overrides,
                *((resume, save_every) if resume or save_every is not None else ()),
            )
        )
        expected[exp_id] = dict(
            cfg,
            exp_id=exp_id,
            device="cuda",
            no_ledger=True,
            split=eval_split,
            max_targets_per_writer=max_targets_per_writer,
            split_hash=split_hash(),
            output_root=str(MOUNT / "runs" / exp_id),
            save_every=save_every if save_every is not None else cfg.get("save_every", 0),
            resume_checkpoint="auto" if resume else cfg.get("resume_checkpoint"),
        )
        if cfg.get("cache_dir"):
            expected[exp_id]["cache_dir"] = str(MOUNT / INPUTS[1])
        if cfg.get("extra_cache_dirs"):
            expected[exp_id]["extra_cache_dirs"] = _extra_cache_paths(cfg)
        if max_steps is not None:
            expected[exp_id]["max_steps"] = max_steps

    commit = None
    if append_ledger:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not skip_sync:
        sync_data()

    results, failures = {}, []
    if gpu != MODAL_GPU:
        raise ValueError(f"Set MODAL_GPU={gpu} in the environment to launch on {gpu} (loaded with {MODAL_GPU})")
    responses = run_experiment_remote.starmap(jobs, return_exceptions=True)
    for job, response in zip(jobs, responses, strict=True):
        requested = job[1]
        try:
            if isinstance(response, Exception):
                raise response
            exp_id, metrics, files = response
            if exp_id != requested:
                raise ValueError(f"unexpected returned ID {exp_id}")
            save_result(exp_id, metrics, files, expected[requested], commit)
            results[exp_id] = metrics
        except Exception as exc:
            failures.append(f"{requested}: {exc}")
    if results:
        print_comparison(results)
    if failures:
        raise RuntimeError("\n".join(failures))
