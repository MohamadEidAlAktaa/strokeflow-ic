"""Shared device selection, precision and wall-clock timing for the training scripts."""

from contextlib import nullcontext
from time import perf_counter

import torch

DEVICES = ("cpu", "mps", "cuda")


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def configure_device(device):
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True


def autocast(device, amp_bf16=True, *, mps_dtype=None):
    if device == "cuda" and amp_bf16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if device == "mps" and mps_dtype is not None:
        return torch.autocast("mps", dtype=mps_dtype)
    return nullcontext()


def timestamp(device):
    """Wait for pending kernels on both sides of a timed region."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    return perf_counter()
