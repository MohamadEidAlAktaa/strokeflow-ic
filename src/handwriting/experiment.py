"""Experiment configuration shared by the local and Modal entrypoints."""

import re
from pathlib import Path

import yaml


def valid_exp_id(name):
    return (
        isinstance(name, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is not None
        and name.lower() != "eval"
    )


def read_config(path):
    """Variants inherit a sibling YAML file, overriding individual model options."""
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if "extends" in config:
        base = read_config(path.parent / config.pop("extends"))
        config["model_args"] = base.get("model_args", {}) | config.get("model_args", {})
        config = base | config
    if not valid_exp_id(config["exp_id"]):
        raise ValueError("invalid or reserved experiment ID")
    return config
