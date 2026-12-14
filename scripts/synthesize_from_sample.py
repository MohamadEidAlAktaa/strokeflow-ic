"""Synthesize handwriting from transcribed PDF or photo reference lines."""

import argparse
import math
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
from handwriting.eval.renderer import export_svg, render_appearance
from handwriting.ingest import ingest_reference
from handwriting.model import StrokeFlowIC, adapt_writer_lora
from handwriting.model.conditioning import align_reference
from handwriting.repr.abs_coords import GEOM_DIMS, ChannelStats
from handwriting.runtime import DEVICES, configure_device, default_device


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--ref-text", required=True, help="One transcript per detected line, separated by newlines"
    )
    parser.add_argument("--target-text", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--htr-checkpoint", type=Path, default=Path("checkpoints/eval/htr.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--device", choices=DEVICES, default=default_device())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adapt-steps", type=int, default=0)
    parser.add_argument("--adapt-rank", type=int, default=8)
    parser.add_argument("--adapt-lr", type=float, default=1e-3)
    parser.add_argument("--adapt-prior-weight", type=float, default=0.05)
    parser.add_argument("--line-width", type=int, default=22, help="Maximum characters per line")
    parser.add_argument("--nfe", type=int, help="Override checkpoint ODE evaluation budget")
    parser.add_argument("--solver", choices=("euler", "midpoint", "heun"))
    parser.add_argument("--cfg-text", type=float)
    parser.add_argument("--cfg-style", type=float)
    parser.add_argument("--style-cfg-interval", type=float, nargs=2, metavar=("LO", "HI"))
    parser.add_argument("--no-style-cfg-interval", action="store_true")
    parser.add_argument("--pen-threshold", type=float)
    args = parser.parse_args(argv)
    if (
        not args.target_text.strip()
        or not args.ref_text.strip()
        or any(not line.strip() for line in args.ref_text.splitlines())
    ):
        parser.error("provide nonempty target text and a transcript for each reference line")
    if args.line_width < 1 or (args.nfe is not None and args.nfe < 1):
        parser.error("line width and NFE must be positive")
    if (
        args.adapt_steps < 0
        or args.adapt_rank < 1
        or args.adapt_lr <= 0
        or args.adapt_prior_weight < 0
    ):
        parser.error("invalid adaptation settings")
    return args


def _vocab(saved):
    vocab = CharVocab(saved["tokens"][2:])
    if vocab.tokens != saved["tokens"]:
        raise ValueError("incompatible checkpoint vocabulary")
    return vocab


def load_generator(path, device):
    """Reconstruct a runner checkpoint without the BRUSH dataset or cache."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if cfg.get("model", "strokeflow_ic") != "strokeflow_ic":
        raise ValueError("expected a StrokeFlowIC checkpoint")
    state = saved.get("ema_state_dict", saved["state_dict"])
    options = cfg.get("model_args", {}).copy()
    representation = options.get("representation")
    if representation in GEOM_DIMS:
        options["stats"] = ChannelStats(
            representation, state["w_bar"].item(), state["stats_mean"], state["stats_std"]
        )
    model = StrokeFlowIC(_vocab(saved), **options)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg.get("sampling", {}).copy()


def _page(lines, appearance, svg=None):
    """Lay out y-up trajectories at a common scale, keeping each terminal lift."""
    blocks = []
    top = 0.0
    for line in lines:
        points = line.geometry
        points[:, 0] -= points[:, 0].min()
        points[:, 1] += top - points[:, 1].max()
        top = float(points[:, 1].min()) - 0.8
        blocks.append(points)
    ink = np.concatenate(blocks)
    pad = max(16, math.ceil(64 * appearance.nib_width_rel))
    height = math.ceil(64 * max(0.25, float(np.ptp(ink[:, 1])))) + 2 * pad
    if svg is not None:
        export_svg(ink, svg, appearance, height=height, pad=pad)
    return Image.fromarray(render_appearance(ink, appearance, height=height, pad=pad))


def _comparison(reference, generated):
    panels = [reference, generated.copy()]
    for panel in panels:
        panel.thumbnail((900, 1100), Image.Resampling.LANCZOS)
    width = max(360, *(p.width for p in panels)) + 40
    canvas = Image.new("RGB", (2 * width, max(p.height for p in panels) + 76), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, 48), fill="#162a40")
    draw.line((width, 48, width, canvas.height), fill="#c9d2db")
    for i, (label, panel) in enumerate(zip(("Reference", "Synthesized"), panels)):
        left = i * width
        draw.text((left + 20, 12), label, fill="white", font=ImageFont.load_default(size=20))
        canvas.paste(panel, (left + 20, 62))
    return canvas


def main(argv=None):
    args = parse_args(argv)
    configure_device(args.device)
    torch.manual_seed(args.seed)
    refs, appearance = ingest_reference(args.reference, transcript=args.ref_text)
    if not refs:
        raise ValueError("no reference ink detected")
    saved = torch.load(args.htr_checkpoint, map_location="cpu", weights_only=True)
    htr = OnlineCTCHTR(_vocab(saved))
    htr.load_state_dict(saved["state_dict"])
    htr.to(args.device).eval()
    # The user supplied the transcript explicitly. Accept any finite Viterbi path.
    refs = [align_reference(s, htr, confidence=0.0) for s in refs]
    for ref in refs:
        if ref.char_ids is None:
            print(f"Warning: no CTC path for {ref.sample_id}, using unaligned ink", file=sys.stderr)
    model, sampling = load_generator(args.checkpoint, args.device)
    for key in ("nfe", "solver", "cfg_text", "cfg_style", "pen_threshold"):
        if getattr(args, key) is not None:
            sampling[key] = getattr(args, key)
    if args.no_style_cfg_interval:
        sampling["style_cfg_interval"] = None
    elif args.style_cfg_interval is not None:
        sampling["style_cfg_interval"] = tuple(args.style_cfg_interval)
    texts = [
        line
        for paragraph in args.target_text.splitlines()
        for line in textwrap.wrap(paragraph, width=args.line_width, break_on_hyphens=False)
    ]
    unknown = set("".join(texts)) - model.vocab.ids.keys()
    if unknown:
        print(
            f"Warning: characters outside the generator vocabulary: {sorted(unknown)}",
            file=sys.stderr,
        )
    adaptation = (
        adapt_writer_lora(
            model,
            refs,
            steps=args.adapt_steps,
            rank=args.adapt_rank,
            lr=args.adapt_lr,
            prior_weight=args.adapt_prior_weight,
        )
        if args.adapt_steps
        else nullcontext()
    )
    generated = []
    with adaptation:
        # Share fitted reference tokens while bounding the ODE batch on long pages.
        for i in range(0, len(texts), 8):
            generated.extend(model.sample_many(refs, texts[i : i + 8], **sampling))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    page = _page(generated, appearance, out / "synthesized.svg")
    page.save(out / "synthesized_appearance.png")
    _comparison(_page(refs, appearance), page).save(out / "comparison.png")
    print(f"Saved {len(texts)} synthesized lines and comparison to {out}")


if __name__ == "__main__":
    main()
